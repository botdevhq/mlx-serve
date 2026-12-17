//! Native Metal dispatch for DeepSeek-V4.1 BF16, MXFP4 and MXFP8 models.
const std = @import("std");

fn ci(x: usize) c_int {
    return @intCast(x);
}

pub fn section(comptime bundle: []const u8, comptime key: []const u8) [:0]const u8 {
    @setEvalBranchQuota(5_000_000);
    const tag = "// @section " ++ key ++ "\n";
    const start = (std.mem.indexOf(u8, bundle, tag) orelse @compileError("missing Metal section: " ++ key)) + tag.len;
    const stop = std.mem.indexOfPos(u8, bundle, start, "// @section ") orelse @compileError("unterminated Metal section");
    return bundle[start..stop] ++ "\n";
}

pub fn Backend(comptime mlx: type, comptime ds: type, comptime bundle: []const u8) type {
    return struct {
        const A = mlx.mlx_array;
        const K = mlx.mlx_fast_metal_kernel;
        const Cfg = mlx.mlx_fast_metal_kernel_config;
        const Scope = ds.Scope;
        const Model = ds.Dsv41Model;
        const none: A = .{ .ctx = null };
        const common = section(bundle, "common");
        const mpp_hdr = section(bundle, "mpp_hdr");

        pub const Kernels = struct {
            woa_bf16: K = .{},
            woa_bf16_mgk: K = .{},
            lin_bf16_sg8: K = .{},
            topk_fast: K = .{},
            wide_red1_hc: K = .{},
            moe_sort: K = .{},
            nax: bool = false,

            pub fn init(nax: bool) !Kernels {
                var self: Kernels = .{ .nax = nax };
                errdefer self.deinit();
                if (nax) {
                    self.woa_bf16 = try ds.buildKernel(
                        "dsv41_lossless_woa_bf16",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_woa_bf16"),
                        mpp_hdr,
                    );
                    self.woa_bf16_mgk = try ds.buildKernel(
                        "dsv41_lossless_woa_bf16_mgk",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_woa_bf16_mgk"),
                        mpp_hdr,
                    );
                    self.lin_bf16_sg8 = try ds.buildKernel(
                        "dsv41_lossless_lin_bf16_sg8",
                        &.{ "x", "w", "meta" },
                        &.{"y"},
                        comptime section(bundle, "lossless_lin_bf16_sg8"),
                        mpp_hdr,
                    );
                }
                self.topk_fast = try ds.buildKernel(
                    "dsv41_lossless_topk",
                    &.{"x"},
                    &.{"out"},
                    comptime section(bundle, "lossless_topk"),
                    common,
                );
                self.wide_red1_hc = try ds.buildKernel(
                    "dsv41_lossless_wide_reduce_1_hc",
                    &.{ "p0", "inv", "sh", "res", "post", "comb" },
                    &.{"y"},
                    comptime section(bundle, "lossless_wide_reduce_1_hc"),
                    "",
                );
                self.moe_sort = try ds.buildKernel(
                    "dsv41_lossless_moe_sort",
                    &.{ "idx", "wts" },
                    &.{ "rows", "sidx", "inv", "ws" },
                    comptime section(bundle, "lossless_moe_sort"),
                    "",
                );
                return self;
            }

            pub fn deinit(self: Kernels) void {
                for ([_]K{ self.woa_bf16, self.woa_bf16_mgk, self.lin_bf16_sg8, self.topk_fast, self.wide_red1_hc, self.moe_sort }) |k| {
                    if (k.ctx != null) _ = mlx.mlx_fast_metal_kernel_free(k);
                }
            }
        };

        fn launch(sc: *Scope, kernel: K, inputs: []const A, cfg: Cfg, comptime n_out: usize) ![n_out]A {
            const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
            defer _ = mlx.mlx_vector_array_free(iv);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kernel, iv, cfg, sc.s));
            var out: [n_out]A = undefined;
            for (&out, 0..) |*o, i| {
                var a = mlx.mlx_array_new();
                o.* = try sc.res(mlx.mlx_vector_array_get(&a, ov, i), &a);
            }
            return out;
        }

        fn u32Arr(sc: *Scope, data: []const u32) !A {
            return sc.keep(mlx.mlx_array_new_data(data.ptr, &[_]c_int{ci(data.len)}, 1, .uint32));
        }

        /// Grouped BF16 wo_a on Metal 4 NAX (execution_simdgroups<8>, 128x128 dynamic_extent) with
        /// order1 group-interleaved grid and fused [G, M, N] -> [M, G*N] output store (zero transpose).
        pub fn woaGroupedBf16(sc: *Scope, m: *const Model, ob: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.woa_bf16.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(ob) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(ob);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 3 or ws.len != 3 or xs[1] < 1024) return null;
            if (xs[0] != ws[0] or xs[2] != ws[2]) return null;
            const g: usize = @intCast(xs[0]);
            const rows: usize = @intCast(xs[1]);
            const k: usize = @intCast(xs[2]);
            const n: usize = @intCast(ws[1]);
            if (g == 0 or n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(g), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(g * n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(g * (n / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            return (try launch(sc, kernels.woa_bf16, &.{ ob, w_dense, meta }, cfg, 1))[0];
        }

        /// Zero-concat grouped BF16 wo_a on Metal 4 NAX reading direct [M, G, K] heads region
        /// (produced by sat pv_heads) and storing [M, G*N] bf16.
        pub fn woaGroupedBf16Mgk(sc: *Scope, m: *const Model, x_mgk: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.woa_bf16_mgk.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x_mgk) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(x_mgk);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 3 or ws.len != 3 or xs[0] < 1024) return null;
            if (xs[1] != ws[0] or xs[2] != ws[2]) return null;
            const rows: usize = @intCast(xs[0]);
            const g: usize = @intCast(xs[1]);
            const k: usize = @intCast(xs[2]);
            const n: usize = @intCast(ws[1]);
            if (g == 0 or n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(g), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(g * n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(g * (n / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K_DIM", ci(k)));
            return (try launch(sc, kernels.woa_bf16_mgk, &.{ x_mgk, w_dense, meta }, cfg, 1))[0];
        }

        /// BF16 dense linear y = x @ w^T via Metal 4 NAX sg8 128x128 for wide projections
        /// (wq_b, wo_b, shared_gu/down, engram wkv at M >= 2048, N >= 4096).
        pub fn linearBf16Sg8Dense(sc: *Scope, m: *const Model, x: A, w_dense: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.lin_bf16_sg8.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x) != .bfloat16 or mlx.mlx_array_dtype(w_dense) != .bfloat16) return null;
            const xs = mlx.getShape(x);
            const ws = mlx.getShape(w_dense);
            if (xs.len != 2 or ws.len != 2 or xs[0] < 1024 or xs[1] != ws[1]) return null;
            const rows: usize = @intCast(xs[0]);
            const n: usize = @intCast(ws[0]);
            const k: usize = @intCast(xs[1]);
            if (n == 0 or n % 128 != 0 or k == 0 or k % 64 != 0) return null;

            const meta = try u32Arr(sc, &[_]u32{ @intCast(rows), @intCast(n), @intCast(k) });
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(n) }, 2, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(((n + 127) / 128) * 256), ci((rows + 127) / 128), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            return (try launch(sc, kernels.lin_bf16_sg8, &.{ x, w_dense, meta }, cfg, 1))[0];
        }

        pub fn linearBf16Sg8(sc: *Scope, m: *const Model, l: *const ds.Lin, x: A) !?A {
            const kernels = m.lossless orelse return null;
            if (!kernels.nax or kernels.lin_bf16_sg8.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (l.ext != null or l.qp.mode == .fitq or mlx.mlx_array_dtype(x) != .bfloat16) return null;
            const xs = mlx.getShape(x);
            if (xs.len != 2 or xs[0] < 2048) return null;
            const wd = if (l.s.ctx != null) blk: {
                if (l.qp.mode != .mxfp8) return null;
                const ws = mlx.getShape(l.w);
                if (ws.len != 2 or ws[0] < 4096 or @mod(ws[0], 128) != 0) return null;
                break :blk try l.dense(sc, .bfloat16);
            } else blk: {
                if (mlx.mlx_array_dtype(l.w) != .bfloat16) return null;
                const ws = mlx.getShape(l.w);
                if (ws.len != 2 or ws[0] < 4096 or @mod(ws[0], 128) != 0) return null;
                break :blk l.w;
            };
            return linearBf16Sg8Dense(sc, m, x, wd);
        }

        /// Bit-exact 2-pass 10-bit 4-banked radix + bitonic top-k selection for long index scans.
        pub fn topkFast(sc: *Scope, m: *const Model, x: A, k: usize) !?A {
            const kernels = m.lossless orelse return null;
            if (kernels.topk_fast.ctx == null or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_ndim(x) != 2 or k == 0 or k > 512) return null;
            const xs = mlx.getShape(x);
            if (xs[0] <= 0 or xs[1] < 4096 or @as(usize, @intCast(xs[1])) < k) return null;
            const tg: usize = if (m.topk_tg >= 512) 512 else if (m.topk_tg >= 256) 256 else return null;
            const xf = if (mlx.mlx_array_dtype(x) == .float32) x else try sc.astype(x, .float32);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ xs[0], ci(k) }, 2, .int32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(tg), xs[0], 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, ci(tg), 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", ci(tg)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", ci(k)));
            return (try launch(sc, kernels.topk_fast, &.{xf}, cfg, 1))[0];
        }

        /// Fused vectorized (vec4) MoE routed combine + shared add + HC expand.
        pub fn wideReduce1Hc(sc: *Scope, m: *const Model, dn: A, inv: A, sh: A, x1: A, sp: *const ds.Split, topk: usize) !?A {
            const kernels = m.lossless orelse return null;
            if (kernels.wide_red1_hc.ctx == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            if (mlx.mlx_array_dtype(x1) != .bfloat16 or mlx.mlx_array_dtype(sp.post) != .float32 or mlx.mlx_array_dtype(sp.comb) != .float32) return null;
            const x1s = mlx.getShape(x1);
            if (x1s.len != 3 or x1s[0] <= 0 or x1s[1] <= 0 or x1s[1] > 8 or x1s[2] <= 0 or @mod(x1s[2], 4) != 0) return null;
            const rows: usize = @intCast(x1s[0]);
            const hc: usize = @intCast(x1s[1]);
            const d: usize = @intCast(x1s[2]);
            const n = rows * topk;
            if (mlx.mlx_array_size(inv) != n or mlx.mlx_array_size(dn) != n * d or mlx.mlx_array_size(sh) != rows * d) return null;
            const dn2 = try sc.reshape(if (mlx.mlx_array_dtype(dn) == .bfloat16) dn else try sc.astype(dn, .bfloat16), &.{ ci(n), ci(d) });
            const sh2 = if (mlx.mlx_array_dtype(sh) == .bfloat16) sh else try sc.astype(sh, .bfloat16);
            const inv_u = if (mlx.mlx_array_dtype(inv) == .uint32) inv else try sc.astype(inv, .uint32);
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ ci(rows), ci(hc), ci(d) }, 3, .bfloat16));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, ci(d / 4), ci(rows), 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "D", ci(d)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", ci(topk)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HC", ci(hc)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", .bfloat16));
            return (try launch(sc, kernels.wide_red1_hc, &.{ dn2, inv_u, sh2, x1, sp.post, sp.comb }, cfg, 1))[0];
        }

        pub const SortOut = struct { rows: A, sidx: A, inv: A, ws: A };

        /// Single-TG stable GPU counting sort for decode MoE batches (n <= 512, E <= 384).
        pub fn moeSortSmall(sc: *Scope, m: *const Model, idx_flat: A, wts_flat: A, num_experts: usize, topk: usize) !?SortOut {
            const kernels = m.lossless orelse return null;
            if (kernels.moe_sort.ctx == null or !mlx.streamIsGpu(sc.s)) return null;
            const n = mlx.mlx_array_size(idx_flat);
            if (n == 0 or n > 512 or num_experts == 0 or num_experts > 384 or topk == 0 or mlx.mlx_array_size(wts_flat) != n) return null;
            const idx_u = if (mlx.mlx_array_dtype(idx_flat) == .uint32) idx_flat else try sc.astype(idx_flat, .uint32);
            const wts_f = if (mlx.mlx_array_dtype(wts_flat) == .float32) wts_flat else try sc.astype(wts_flat, .float32);
            const e_cap: usize = num_experts;
            const cfg = mlx.mlx_fast_metal_kernel_config_new();
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .uint32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ci(n)}, 1, .float32));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E_MAX", ci(e_cap)));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", ci(topk)));
            const outs = try launch(sc, kernels.moe_sort, &.{ idx_u, wts_f }, cfg, 4);
            return .{ .rows = outs[0], .sidx = outs[1], .inv = outs[2], .ws = outs[3] };
        }

        /// Native MXFP4 decode-width NAX MoE (L <= region_rows, n <= 512) using single-launch
        /// GPU counting sort + exact sortedGateUpPaired/sortedBank + fused vec4 wideReduce1Hc.
        pub fn moeNaxSortedHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            if (m.lossless == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const e = &ly.experts;
            const gu = e.gu orelse return null;
            if (gu.qp.mode != .mxfp4 or e.down.qp.mode != .mxfp4 or gu.s.ctx == null or e.down.s.ctx == null) return null;
            const xs = mlx.getShape(x);
            const is_ = mlx.getShape(idx);
            if (xs.len != 2 or is_.len != 2 or xs[0] != is_[0]) return null;
            const L: usize = @intCast(xs[0]);
            const d: usize = @intCast(xs[1]);
            const k: usize = @intCast(is_[1]);
            const n = L * k;
            const num_experts: usize = @intCast(mlx.getShape(gu.w)[0]);
            if (L == 0 or L > ds.region_rows or n > 512 or num_experts > 384 or d % 4 != 0) return null;
            const flat = try sc.reshape(if (mlx.mlx_array_dtype(idx) == .uint32) idx else try sc.astype(idx, .uint32), &.{ci(n)});
            const wflat = try sc.reshape(if (mlx.mlx_array_dtype(wts) == .float32) wts else try sc.astype(wts, .float32), &.{ci(n)});
            const sr = (try moeSortSmall(sc, m, flat, wflat, num_experts, k)) orelse return null;
            const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
            const act = (try ds.sortedGateUpPaired(sc, m, &gu, x3, sr.rows, sr.sidx, sr.ws)) orelse blk: {
                const y = try ds.sortedBank(sc, x3, sr.rows, &gu, sr.sidx);
                const inter = @as(usize, @intCast(mlx.getShape(y)[2])) / 2;
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), sr.ws, lim }, &.{ ci(n), 1, ci(inter) }, .bfloat16, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
            };
            const dn = try ds.sortedBank(sc, act, null, &e.down, sr.sidx);
            return try wideReduce1Hc(sc, m, dn, sr.inv, sh, x1, sp, k);
        }

        /// Native wide prefill MoE + HC expand using sorted gather_qmm_nax + fused vec4 wideReduce1Hc.
        pub fn moeWideNativeHc(sc: *Scope, m: *const Model, ly: *const ds.Layer, x: A, idx: A, wts: A, sh: A, x1: A, sp: *const ds.Split) !?A {
            if (m.lossless == null or m.act != .bfloat16 or !mlx.streamIsGpu(sc.s)) return null;
            const e = &ly.experts;
            if (e.gu == null or e.down.qp.mode != .mxfp4 or e.down.s.ctx == null) return null;
            const gu = e.gu.?;
            if (gu.qp.mode != .mxfp4 or gu.s.ctx == null) return null;
            const xs = mlx.getShape(x);
            const is_ = mlx.getShape(idx);
            if (xs.len != 2 or is_.len != 2 or xs[0] != is_[0]) return null;
            const L: usize = @intCast(xs[0]);
            const d: usize = @intCast(xs[1]);
            const k: usize = @intCast(is_[1]);
            const n = L * k;
            if (L <= ds.region_rows or d % 4 != 0) return null;

            const flat = try sc.reshape(try sc.astype(idx, .uint32), &.{ci(n)});
            var oo = mlx.mlx_array_new();
            const order = try sc.res(mlx.mlx_argsort_axis(&oo, flat, 0, sc.s), &oo);
            var oi = mlx.mlx_array_new();
            const inv = try sc.res(mlx.mlx_argsort_axis(&oi, order, 0, sc.s), &oi);
            const rows = try sc.op2(mlx.mlx_floor_divide, order, try sc.u(@intCast(k)));
            const sidx = try sc.take(flat, order, 0);
            const x3 = try sc.reshape(x, &.{ ci(L), 1, ci(d) });
            const w_sorted = try sc.take(try sc.reshape(wts, &.{ci(n)}), order, 0);
            const act = (try ds.sortedGateUpPaired(sc, m, &gu, x3, rows, sidx, w_sorted)) orelse blk: {
                const y = try ds.sortedBank(sc, x3, rows, &gu, sidx);
                const inter = @as(usize, @intCast(mlx.getShape(y)[2])) / 2;
                const lim = try sc.keep(mlx.mlx_array_new_data(&[_]f32{m.cfg.dsv4_swiglu_limit}, &[_]c_int{1}, 1, .float32));
                break :blk try ds.flatKernel(sc, m.moe_act_kernel, &.{ try sc.reshape(y, &.{ ci(n), ci(2 * inter) }), w_sorted, lim }, &.{ ci(n), 1, ci(inter) }, .bfloat16, n * inter, &.{.{ .name = "N", .v = ci(inter) }});
            };
            const dn = try ds.sortedBank(sc, act, null, &e.down, sidx);
            return try wideReduce1Hc(sc, m, dn, inv, sh, x1, sp, k);
        }

        pub fn testDevice(s: mlx.mlx_stream, use_nax: bool) !void {
            const a = std.testing.allocator;
            const m = try a.create(Model);
            defer a.destroy(m);
            m.act = .bfloat16;
            m.s = s;
            m.topk_tg = 512;
            m.cfg.dsv4_swiglu_limit = 10.0;
            m.topk_kernel = try ds.buildKernel("dsv41_topk_ref", &.{"x"}, &.{"out"}, ds.TOPK_SOURCE, ds.TOPK_HEADER);
            defer _ = mlx.mlx_fast_metal_kernel_free(m.topk_kernel);
            m.moe_act_kernel = try ds.buildKernel("dsv41_moe_act_ref", &.{ "y", "wts", "lim" }, &.{"out"}, ds.MOE_ACT_SOURCE, "");
            defer _ = mlx.mlx_fast_metal_kernel_free(m.moe_act_kernel);
            m.moe_combine_kernel = try ds.buildKernel("dsv41_moe_comb_ref", &.{ "dn", "inv", "sh" }, &.{"out"}, ds.MOE_COMBINE_SOURCE, "");
            defer _ = mlx.mlx_fast_metal_kernel_free(m.moe_combine_kernel);
            m.lossless = try Kernels.init(use_nax);
            defer m.lossless.?.deinit();

            var sc = Scope.init(a, s);
            defer sc.deinit();

            // Check full and partial tiles against the dense BF16 matmul.
            if (use_nax) {
                const wg: usize = 2;
                const wn: usize = 128;
                const wk: usize = 256;
                const wf = try a.alloc(f32, wg * wn * wk);
                defer a.free(wf);
                for (wf, 0..) |*v, i| {
                    const sgn: f32 = if (((i * 7 + 3) & 1) != 0) -1.0 else 1.0;
                    v.* = sgn * (0.02 + 0.01 * @as(f32, @floatFromInt(i % 13)));
                }
                const wd = try sc.astype(try sc.keep(mlx.mlx_array_new_data(wf.ptr, &[_]c_int{ ci(wg), ci(wn), ci(wk) }, 3, .float32)), .bfloat16);
                for ([_]usize{ 1024, 1031, 1665, 1793 }) |wm| {
                    const xf = try a.alloc(f32, wg * wm * wk);
                    defer a.free(xf);
                    for (xf, 0..) |*v, i| {
                        const sgn: f32 = if (((i * 5 + 1) & 1) != 0) -1.0 else 1.0;
                        v.* = sgn * (0.1 + 0.03 * @as(f32, @floatFromInt(i % 17)));
                    }
                    const ob = try sc.astype(try sc.keep(mlx.mlx_array_new_data(xf.ptr, &[_]c_int{ ci(wg), ci(wm), ci(wk) }, 3, .float32)), .bfloat16);
                    const y_got = (try woaGroupedBf16(&sc, m, ob, wd)).?;
                    const y_ref = try sc.reshape(try sc.transpose(try sc.matmul(ob, try sc.transpose(wd, &.{ 0, 2, 1 })), &.{ 1, 0, 2 }), &.{ ci(wm), ci(wg * wn) });
                    const g32 = try sc.astype(y_got, .float32);
                    const r32 = try sc.astype(y_ref, .float32);
                    try mlx.check(mlx.mlx_array_eval(g32));
                    try mlx.check(mlx.mlx_array_eval(r32));
                    const gp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
                    const rp = mlx.mlx_array_data_float32(r32) orelse return error.NoData;
                    for (gp[0 .. wm * wg * wn], rp[0 .. wm * wg * wn]) |gv, rv| {
                        try std.testing.expectApproxEqAbs(rv, gv, 0.005);
                    }
                    // Direct [M, G, K] mgk kernel parity
                    const ob_mgk = try sc.transpose(ob, &.{ 1, 0, 2 });
                    const y_mgk = (try woaGroupedBf16Mgk(&sc, m, ob_mgk, wd)).?;
                    const m32 = try sc.astype(y_mgk, .float32);
                    try mlx.check(mlx.mlx_array_eval(m32));
                    const mp = mlx.mlx_array_data_float32(m32) orelse return error.NoData;
                    for (mp[0 .. wm * wg * wn], rp[0 .. wm * wg * wn]) |mv, rv| {
                        try std.testing.expectApproxEqAbs(rv, mv, 0.005);
                    }
                    // Dense BF16 sg8 linear parity
                    const x2 = try sc.reshape(ob_mgk, &.{ ci(wm), ci(wg * wk) });
                    const w2 = try sc.reshape(wd, &.{ ci(wn), ci(wg * wk) });
                    const l_got = (try linearBf16Sg8Dense(&sc, m, x2, w2)).?;
                    const l_ref = try sc.matmul(x2, try sc.transpose(w2, &.{ 1, 0 }));
                    const lg32 = try sc.astype(l_got, .float32);
                    const lr32 = try sc.astype(l_ref, .float32);
                    try mlx.check(mlx.mlx_array_eval(lg32));
                    try mlx.check(mlx.mlx_array_eval(lr32));
                    const lgp = mlx.mlx_array_data_float32(lg32) orelse return error.NoData;
                    const lrp = mlx.mlx_array_data_float32(lr32) orelse return error.NoData;
                    for (lgp[0 .. wm * wn], lrp[0 .. wm * wn]) |gv, rv| {
                        try std.testing.expectApproxEqAbs(rv, gv, 0.005);
                    }
                }
            }

            // 2. Bit-exact 2-pass topkFast vs stock topk_kernel AND stable CPU reference
            // across both TG=256 and TG=512 (including 1,024 equal max scores tie-branch race stress).
            for ([_]usize{ 256, 512 }) |tg_val| {
                m.topk_tg = tg_val;
                for ([_]usize{ 4096, 4099 }) |ncols| {
                    const nrows: usize = 10;
                    const buf = try a.alloc(f32, nrows * ncols);
                    defer a.free(buf);
                    for (0..nrows) |r| {
                        for (0..ncols) |c| {
                            const idx = r * ncols + c;
                            if (r == 0) {
                                const mix: u32 = @truncate(((c +% 17) *% 2654435761) ^ (c >> 3));
                                buf[idx] = @as(f32, @floatFromInt(@as(i32, @intCast(mix & 65535)) - 32768)) * 0.001;
                            } else if (r == 1) {
                                buf[idx] = @floatFromInt(@as(i32, @intCast((c * 7 + 3) % 8)) - 4);
                            } else if (r == 2) {
                                buf[idx] = 0.0;
                            } else if (r == 3) {
                                buf[idx] = if (c > 2500) -std.math.inf(f32) else @as(f32, @floatFromInt(@as(i32, @intCast((c * 13) % 500)))) * 0.01;
                            } else if (r == 4) {
                                // 1,024 equal maximum scores (c_bin = 1024 <= MAX_EQ, n_ties = 1024 > need_ties = 512)
                                buf[idx] = if ((c % 4) == 0 and c < 4096) 1.0 else -1.0;
                            } else if (r == 5) {
                                // 200 strictly greater + 1,024 equal threshold ties
                                buf[idx] = if (c < 200) 2.0 else if (c < 1224) 1.0 else -1.0;
                            } else {
                                const mix: u32 = @truncate(((r * 997 +% c * 31) *% 2246822519) ^ (c >> 2));
                                buf[idx] = @as(f32, @floatFromInt(@as(i32, @intCast(mix & 4095)) - 2048)) * 0.01;
                            }
                        }
                    }
                    const xa = try sc.keep(mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ ci(nrows), ci(ncols) }, 2, .float32));
                    const got = (try topkFast(&sc, m, xa, 512)).?;
                    const rcfg = mlx.mlx_fast_metal_kernel_config_new();
                    defer _ = mlx.mlx_fast_metal_kernel_config_free(rcfg);
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(rcfg, &[_]c_int{ ci(nrows), 512 }, 2, .int32));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(rcfg, 256, ci(nrows), 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(rcfg, 256, 1, 1));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rcfg, "TG", 256));
                    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(rcfg, "K", 512));
                    const ref = (try launch(&sc, m.topk_kernel, &.{xa}, rcfg, 1))[0];
                    try mlx.check(mlx.mlx_array_eval(got));
                    try mlx.check(mlx.mlx_array_eval(ref));
                    const gp = mlx.mlx_array_data_int32(got) orelse return error.NoData;
                    const rp = mlx.mlx_array_data_int32(ref) orelse return error.NoData;
                    try std.testing.expectEqualSlices(i32, rp[0 .. nrows * 512], gp[0 .. nrows * 512]);
                    // Verify rows 4 & 5 directly against closed-form exact CPU order
                    for (0..512) |i| {
                        try std.testing.expectEqual(@as(i32, @intCast(i * 4)), gp[4 * 512 + i]);
                        try std.testing.expectEqual(@as(i32, @intCast(i)), gp[5 * 512 + i]);
                    }
                }
            }
            m.topk_tg = 512;

            // 3. moeSortSmall + wideReduce1Hc exactness vs reference.
            {
                const rows: usize = 6;
                const topk: usize = 6;
                const d: usize = 512;
                const n = rows * topk;
                var idx_h: [n]u32 = undefined;
                var wts_h: [n]f32 = undefined;
                for (0..n) |i| {
                    idx_h[i] = @intCast((i * 7 + 5) % 16);
                    wts_h[i] = 0.1 + 0.01 * @as(f32, @floatFromInt(i));
                }
                const idx_a = try u32Arr(&sc, &idx_h);
                const wts_a = try sc.keep(mlx.mlx_array_new_data(&wts_h, &[_]c_int{ci(n)}, 1, .float32));
                const sr = (try moeSortSmall(&sc, m, idx_a, wts_a, 384, topk)).?;
                try mlx.check(mlx.mlx_array_eval(sr.rows));
                try mlx.check(mlx.mlx_array_eval(sr.sidx));
                try mlx.check(mlx.mlx_array_eval(sr.inv));
                try mlx.check(mlx.mlx_array_eval(sr.ws));
                const rp = mlx.mlx_array_data_uint32(sr.rows) orelse return error.NoData;
                const sp_ = mlx.mlx_array_data_uint32(sr.sidx) orelse return error.NoData;
                const ip = mlx.mlx_array_data_uint32(sr.inv) orelse return error.NoData;
                const wp = mlx.mlx_array_data_float32(sr.ws) orelse return error.NoData;
                for (1..n) |i| try std.testing.expect(sp_[i - 1] <= sp_[i]);
                for (0..n) |i| {
                    const dst = ip[i];
                    try std.testing.expectEqual(idx_h[i], sp_[dst]);
                    try std.testing.expectEqual(@as(u32, @intCast(i / topk)), rp[dst]);
                    try std.testing.expectEqual(wts_h[i], wp[dst]);
                }

                // Out-of-range expert IDs must clamp to 0 before counting so sidx remains strictly monotonic (one run per expert).
                var bad_idx: [n]u32 = idx_h;
                bad_idx[2] = 999;
                bad_idx[17] = 0xFFFFFFFF;
                bad_idx[31] = 16;
                const bad_a = try u32Arr(&sc, &bad_idx);
                const sr_bad = (try moeSortSmall(&sc, m, bad_a, wts_a, 16, topk)).?;
                try mlx.check(mlx.mlx_array_eval(sr_bad.sidx));
                try mlx.check(mlx.mlx_array_eval(sr_bad.inv));
                const bsp = mlx.mlx_array_data_uint32(sr_bad.sidx) orelse return error.NoData;
                const bip = mlx.mlx_array_data_uint32(sr_bad.inv) orelse return error.NoData;
                for (1..n) |i| try std.testing.expect(bsp[i - 1] <= bsp[i]);
                for (0..n) |i| {
                    const expected_e: u32 = if (bad_idx[i] < 16) bad_idx[i] else 0;
                    try std.testing.expectEqual(expected_e, bsp[bip[i]]);
                }

                const dn_a = try sc.astype(try sc.mul(try sc.ones(&.{ ci(n), ci(d) }, .float32), try sc.f(0.25)), .bfloat16);
                const sh_a = try sc.astype(try sc.mul(try sc.ones(&.{ ci(rows), ci(d) }, .float32), try sc.f(0.5)), .bfloat16);
                const x1_a = try sc.astype(try sc.mul(try sc.ones(&.{ ci(rows), 4, ci(d) }, .float32), try sc.f(0.2)), .bfloat16);
                const post_a = try sc.ones(&.{ ci(rows), 4 }, .float32);
                const comb_a = try sc.mul(try sc.ones(&.{ ci(rows), 4, 4 }, .float32), try sc.f(0.25));
                const hsp: ds.Split = .{ .pre = none, .post = post_a, .comb = comb_a };
                const got_hc = (try wideReduce1Hc(&sc, m, dn_a, sr.inv, sh_a, x1_a, &hsp, topk)).?;
                const comb_ref = try ds.flatKernel(&sc, m.moe_combine_kernel, &.{ dn_a, sr.inv, sh_a }, &.{ ci(rows), ci(d) }, .bfloat16, rows * d, &.{ .{ .name = "D", .v = ci(d) }, .{ .name = "K", .v = ci(topk) } });
                const ref_hc = try ds.hcExpand(&sc, x1_a, comb_ref, &hsp);
                const g32 = try sc.astype(got_hc, .float32);
                const r32 = try sc.astype(ref_hc, .float32);
                try mlx.check(mlx.mlx_array_eval(g32));
                try mlx.check(mlx.mlx_array_eval(r32));
                const ghp = mlx.mlx_array_data_float32(g32) orelse return error.NoData;
                const rhp = mlx.mlx_array_data_float32(r32) orelse return error.NoData;
                for (ghp[0 .. rows * 4 * d], rhp[0 .. rows * 4 * d]) |gv, rv| try std.testing.expectApproxEqAbs(rv, gv, 1e-4);
            }
        }
    };
}
