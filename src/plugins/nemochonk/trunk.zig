//! Loaded NemoChonk trunk and MTP head weights: resolves per-tensor MXFP8 / MXFP4 / NVFP4 / affine / BF16
//! quantization from weight and scale geometry, keeps embeddings and LM head in `[V, D]` layout for `SpecHooks`,
//! and provides core linear, norm, and LM-head operations.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const quant_abi = @import("../../abi/quant.zig");
const mlx = @import("../../mlx/ffi.zig");
const env = @import("server_root").env;
const mxfp8_qmv = @import("../../sdk/blocks/qmm/mxfp8_qmv.zig");
const device = @import("../../mlx/device.zig");
const array = @import("../../mlx/array.zig");
const log = @import("../../sdk/util/log.zig");
const QuantMode = @import("../../sdk/quant/params.zig").QuantMode;
const logits_qmm = @import("../../sdk/blocks/qmm/logits.zig");
const qmatmulBits = @import("../../sdk/blocks/linear/qmatmul.zig").qmatmulBits;
const Layout = @import("../../sdk/quant/layout.zig").Layout;
const config = @import("config.zig");
const kernels = @import("kernels.zig");
const bg4_v3 = @import("bg4_v3.zig");
const media = @import("media.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const gpa = std.heap.c_allocator;

fn useF32Head(mode: QuantMode, metal: bool) bool {
    return metal and mode == .affine;
}

pub const Linear = struct {
    /// Dense: pre-transposed `[in, out]` (except `embed` / `head`, kept `[V, D]`).
    /// Quantized: packed `[out, in_packed]` uint32.
    w: Array = .{},
    /// Dense non-transposed contiguous `[out, in]` backing `w` via zero-copy swapaxes.
    w_nk: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,
};

pub const ExpertStack = struct {
    /// Quantized: `[E, out, in_packed]` uint32. Dense: pre-transposed `[E, in, out]`.
    w: Array = .{},
    s: Array = .{},
    b: Array = .{},
    bits: u32 = 0,
    group_size: u32 = 0,
    mode: QuantMode = .affine,
};

pub const WideConn = struct {
    read_logit: Array,
    write_logit: Array,
    ret_logit: Array,
};

pub const GdpLayer = struct {
    /// Fused `[wq; wk; wv; wo_gate; w_decay; w_beta]` when all 6 share one format; null falls back to separate fields.
    w_in: ?Linear = null,
    wq: Linear = .{},
    wk: Linear = .{},
    wv: Linear = .{},
    wo_gate: Linear = .{},
    w_decay: Linear = .{},
    w_beta: Linear = .{},
    wo: Linear,
    /// Concatenated `[q_conv; k_conv; v_conv]` with shape `[conv_dim, K]`.
    conv_w: Array,
    a_log: Array,
    dt_bias: Array,
    o_norm: Array,
};

pub const Indexer = struct {
    q_input_norm_w: Array,
    q_input_norm_b: Array,
    k_norm_w: Array,
    k_norm_b: Array,
    wq_b: Linear,
    /// Fused `[wk; weights_proj]` when both share one format; null falls back to separate fields.
    wk_wp: ?Linear = null,
    wk: Linear = .{},
    weights_proj: Linear = .{},
};

pub const DsaLayer = struct {
    /// Fused `[wq; wk; wv]` when all 3 share one format; null falls back to separate fields.
    w_qkv: ?Linear = null,
    wq: Linear = .{},
    wk: Linear = .{},
    wv: Linear = .{},
    wo: Linear,
    indexer: ?Indexer = null,
};

pub const DenseFfn = struct {
    w1: Linear,
    w2: Linear,
};

pub const ShortcutMoe = struct {
    /// `[C]` f32 (null for MTP layers which use single residual stream).
    shortcut_reader: Array = .{},
    /// `[D]` (null for MTP when `mtp.shortcut_moe == false`).
    shortcut_norm: Array = .{},
    /// `[E, D]` original dtype router weight; `lmHeadF32` computes exact FP32 routing logits.
    gate_w: Array,
    /// `[E]` f32 (null when `use_load_balancing_bias == false`).
    router_biases: Array = .{},
    down_proj: Linear,
    latent_norm: Array,
    up_proj: Linear,
    shared_w1: Linear = .{},
    shared_w2: Linear = .{},
    experts_w1: ExpertStack = .{},
    experts_w2: ExpertStack = .{},
    bg4: ?bg4_v3.Layer = null,
};

pub const Block = struct {
    spec: config.BlockSpec,
    attn_conn: WideConn,
    attn_norm: Array,
    mixer: union(enum) {
        gdp: GdpLayer,
        dsa: DsaLayer,
    },
    ffn_conn: ?WideConn = null,
    ffn_norm: Array = .{},
    ffn: union(enum) {
        none,
        dense: DenseFfn,
        moe: ShortcutMoe,
    } = .none,
};

pub const MtpLayer = struct {
    attn_norm: Array,
    ffn_norm: Array,
    dsa: DsaLayer,
    ffn: union(enum) {
        dense: DenseFfn,
        moe: ShortcutMoe,
    },
};

pub const MtpHead = struct {
    norm_e: Array,
    norm_h: Array,
    norm: Array,
    linear: Linear,
    layers: []MtpLayer,
};

const Mxfp8Path = enum { sdk, mlx, trial };
const trial_widths = [_]c_int{ 5632, 7168, 22528 };
const Mxfp8Kernel = enum { qmv, @"mlx-fallback" };
var mxfp8_logged: [2][trial_widths.len][std.enums.values(Mxfp8Kernel).len]std.atomic.Value(bool) = @splat(@splat(@splat(.init(false))));

fn mxfp8Path(rows: c_int, k: c_int, nax: bool, trial: bool) Mxfp8Path {
    const min_qmm: c_int = if (nax) 3 else 5;
    if (rows < min_qmm or rows > 8) return .sdk;
    if (trial and rows <= 4 and std.mem.indexOfScalar(c_int, &trial_widths, k) != null) return .trial;
    return .mlx;
}

// Report the actual kernel once per path and shape, including an SDK decline.
fn reportMxfp8(rows: c_int, k: c_int, path: Mxfp8Kernel) void {
    if (rows != 3 and rows != 4) return;
    const i = std.mem.indexOfScalar(c_int, &trial_widths, k) orelse return;
    const seen = &mxfp8_logged[@intCast(rows - 3)][i][@backingInt(path)];
    if (seen.load(.monotonic) or seen.swap(true, .monotonic)) return;
    log.info("[nemochonk] mxfp8 M={d} K={d} path={s}\n", .{ rows, k, @tagName(path) });
}

pub const Model = struct {
    c: *const config.Config,
    caps: abi.Caps,
    s: Stream,
    owned: std.ArrayList(Array) = .empty,
    embed: Linear,
    final_norm: Array,
    readout_logit: Array,
    head: Linear,
    blocks: []Block,
    mtp: ?MtpHead = null,
    mtp_ready: bool = false,
    vision: ?media.State = null,
    tight_vision_mode: bool = false,
    trial_qmv: bool = false,

    pub fn deinit(self: *Model) void {
        if (self.vision) |*v| {
            v.deinit();
            self.vision = null;
        }
        for (self.blocks) |*blk| {
            if (blk.ffn == .moe) {
                if (blk.ffn.moe.bg4) |*bg| bg.deinit();
            }
        }
        if (self.mtp) |mt| gpa.free(mt.layers);
        gpa.free(self.blocks);
        for (self.owned.items) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        self.owned.deinit(gpa);
    }

    pub fn embedding(m: *const Model, ids: Array) !Array {
        const s = m.s;
        if (m.embed.s.ctx == null) {
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_take_axis(&out, m.embed.w, ids, 0, s));
            return out;
        }
        // Quantized embedding table: gather packed rows and dequantize.
        var gw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gw);
        var gs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gs);
        var gb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gb);
        try mlx.check(mlx.mlx_take_axis(&gw, m.embed.w, ids, 0, s));
        try mlx.check(mlx.mlx_take_axis(&gs, m.embed.s, ids, 0, s));
        if (m.embed.b.ctx != null) {
            try mlx.check(mlx.mlx_take_axis(&gb, m.embed.b, ids, 0, s));
        }
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_dequantize(
            &out,
            gw,
            gs,
            gb,
            mlx.mlx_optional_int.some(@intCast(m.embed.group_size)),
            mlx.mlx_optional_int.some(@intCast(m.embed.bits)),
            m.embed.mode.cstr(),
            .{ .ctx = null },
            .{ .value = .bfloat16, .has_value = true },
            s,
        ));
        return out;
    }

    pub fn mm(m: *const Model, l: *const Linear, x: Array) !Array {
        if (l.s.ctx == null and l.w_nk.ctx != null) {
            if (try kernels.denseLinearDecode(m.s, x, l.w_nk)) |y| return y;
        }
        if (l.s.ctx != null and l.mode == .mxfp8 and l.b.ctx == null) {
            const xsh = mlx.getShape(x);
            var rows: c_int = 1;
            if (xsh.len >= 2) {
                for (xsh[0 .. xsh.len - 1]) |dim| rows *= dim;
            }
            const k = if (xsh.len == 0) 0 else xsh[xsh.len - 1];
            const path = mxfp8Path(rows, k, device.naxAvailable(), m.trial_qmv);
            if (path == .trial) {
                if (mxfp8_qmv.linear(x, l.w, l.s, m.s) catch null) |y| {
                    reportMxfp8(rows, k, .qmv);
                    return y;
                }
                reportMxfp8(rows, k, .@"mlx-fallback");
            }
            if (path != .sdk) {
                var out = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_quantized_matmul(
                    &out,
                    x,
                    l.w,
                    l.s,
                    .{ .ctx = null },
                    true,
                    mlx.mlx_optional_int.some(@intCast(l.group_size)),
                    mlx.mlx_optional_int.some(@intCast(l.bits)),
                    "mxfp8",
                    m.s,
                ));
                return out;
            }
        }
        return qmatmulBits(x, l.w, l.s, l.b, l.bits, l.group_size, l.mode, m.s);
    }

    pub fn rmsNorm(m: *const Model, x: Array, w: Array) !Array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_rms_norm(&out, x, w, m.c.rms_norm_eps, m.s));
        return out;
    }

    pub fn layerNorm(m: *const Model, x: Array, w: Array, b: Array, eps: f32) !Array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_layer_norm(&out, x, w, b, eps, m.s));
        return out;
    }

    pub fn lmHead(m: *const Model, x: Array) !Array {
        const s = m.s;
        if (m.head.s.ctx != null) {
            const h = m.head;
            // Keep CUDA and non-affine dispatch (including MXFP8) in qmatmulBits.
            if (!m.c.unemb_logits_in_fp32 or h.b.ctx == null or !useF32Head(h.mode, mlx.streamIsGpu(s))) {
                const raw = try qmatmulBits(x, h.w, h.s, h.b, h.bits, h.group_size, h.mode, s);
                if (!m.c.unemb_logits_in_fp32) return raw;
                defer _ = mlx.mlx_array_free(raw);
                var f = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(f);
                try mlx.check(mlx.mlx_astype(&f, raw, .float32, s));
                return f;
            }
            // Store the accumulator directly. Promoting x in MLX also widens both affine tables.
            if (try logits_qmm.project(x, h.w, h.s, h.b, h.bits, h.group_size, s)) |out| return out;
            var xf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xf);
            try mlx.check(mlx.mlx_astype(&xf, x, .float32, s));
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_quantized_matmul(
                &out,
                xf,
                h.w,
                h.s,
                h.b,
                true,
                mlx.mlx_optional_int.some(@intCast(h.group_size)),
                mlx.mlx_optional_int.some(@intCast(h.bits)),
                h.mode.cstr(),
                s,
            ));
            return out;
        }
        if (m.c.unemb_logits_in_fp32) {
            return kernels.lmHeadF32(s, x, m.head.w);
        }
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, m.head.w, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_matmul(&out, x, wt, s));
        return out;
    }
};

pub fn of(mp: *anyopaque) *Model {
    return @ptrCast(@alignCast(mp));
}

pub fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) abi.Verdict {
    const m = of(mp);
    const l = switch (which) {
        .embed => &m.embed,
        .head => &m.head,
    };
    if (l.w.ctx == null) return abi.Verdict.refuse(.unsupported, "nemochonk: trunk weight missing");
    out.* = .{ .w = .{ .ctx = l.w.ctx }, .scales = .{ .ctx = l.s.ctx }, .biases = .{ .ctx = l.b.ctx } };
    if (l.s.ctx == null) return .ok;
    out.bits = @intCast(l.bits);
    out.group_size = l.group_size;
    out.layout = @backingInt(switch (l.mode) {
        .nvfp4 => Layout.nvfp4,
        .mxfp4 => Layout.mxfp4,
        .mxfp8 => Layout.mxfp8,
        else => Layout.affine,
    });
    return .ok;
}

// ── Loader ──

const QuantGeometry = struct {
    bits: u32,
    group_size: u32,
    mode: QuantMode,
};

fn resolveQuantGeometry(c: *const config.Config, w: Array, s: Array, b: Array, in_dim: u32) !QuantGeometry {
    const wsh = mlx.getShape(w);
    const ssh = mlx.getShape(s);
    if (wsh.len < 2 or ssh.len < 2 or in_dim == 0) return error.InvalidQuantShape;
    const w_cols: u32 = @intCast(wsh[wsh.len - 1]);
    const s_cols: u32 = @intCast(ssh[ssh.len - 1]);
    if (w_cols == 0 or s_cols == 0) return error.InvalidQuantShape;

    const w_elem_bits: u32 = switch (mlx.mlx_array_dtype(w)) {
        .uint32, .int32 => 32,
        .uint16, .int16 => 16,
        .uint8, .int8 => 8,
        else => return error.InvalidQuantShape,
    };
    const packed_bits = w_cols * w_elem_bits;
    if (packed_bits % in_dim != 0 or in_dim % s_cols != 0) return error.InvalidQuantShape;
    const bits = packed_bits / in_dim;
    const group_size = in_dim / s_cols;

    if (b.ctx != null) {
        return .{ .bits = bits, .group_size = group_size, .mode = .affine };
    }
    if (bits == 8 and group_size == 32) return .{ .bits = 8, .group_size = 32, .mode = .mxfp8 };
    if (bits == 4 and group_size == 32) return .{ .bits = 4, .group_size = 32, .mode = .mxfp4 };
    if (bits == 4 and group_size == 16) return .{ .bits = 4, .group_size = 16, .mode = .nvfp4 };
    return .{
        .bits = bits,
        .group_size = group_size,
        .mode = switch (c.quant_mode) {
            .mxfp8 => .mxfp8,
            .mxfp4 => .mxfp4,
            .nvfp4 => .nvfp4,
            else => .affine,
        },
    };
}

const Loader = struct {
    bg4_layouts: [2]bool = .{ false, false },
    src: *const quant_abi.Source,
    c: *const config.Config,
    s: Stream,
    prefix: []const u8,
    owned: *std.ArrayList(Array),

    fn own(l: *Loader, a: Array) !Array {
        if (a.ctx != null) try l.owned.append(gpa, a);
        return a;
    }

    fn keep(l: *Loader, a: Array) !Array {
        if (a.ctx == null) return a;
        var h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(h);
        try mlx.check(mlx.mlx_array_set(&h, a));
        return l.own(h);
    }

    fn key(l: *const Loader, buf: []u8, rel: []const u8) ![]const u8 {
        if (l.prefix.len == 0) return std.fmt.bufPrint(buf, "{s}", .{rel});
        return std.fmt.bufPrint(buf, "{s}.{s}", .{ l.prefix, rel });
    }

    fn getRaw(l: *const Loader, name: []const u8) Array {
        return .{ .ctx = l.src.tensor(name).ctx };
    }

    fn get(l: *const Loader, rel: []const u8) !Array {
        var buf: [256]u8 = undefined;
        return l.getRaw(try l.key(&buf, rel));
    }

    fn need(l: *const Loader, rel: []const u8) !Array {
        var buf: [256]u8 = undefined;
        const full = try l.key(&buf, rel);
        const a = l.getRaw(full);
        if (a.ctx == null) {
            log.err("nemochonk: MISSING WEIGHT: {s}\n", .{full});
            return error.MissingWeight;
        }
        return a;
    }

    fn tensor(l: *Loader, rel: []const u8) !Array {
        return l.keep(try l.need(rel));
    }

    fn f32Tensor(l: *Loader, rel: []const u8, transpose: bool) !Array {
        const raw = try l.need(rel);
        var t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t);
        if (transpose) {
            try mlx.check(mlx.mlx_transpose(&t, raw, l.s));
        } else {
            _ = mlx.mlx_array_set(&t, raw);
        }
        var f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f);
        try mlx.check(mlx.mlx_astype(&f, t, .float32, l.s));
        const out = try l.own(try array.materializedOwnedCopy(l.s, f));
        try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    /// Ensures packed quantized weights are uint32 for MLX quantized_matmul / gather_qmm.
    fn packAsU32(l: *Loader, w: Array) !Array {
        if (mlx.mlx_array_dtype(w) == .uint32) return l.keep(w);
        if (mlx.mlx_array_dtype(w) == .uint8) {
            const wc = try array.materializedOwnedCopy(l.s, w);
            defer _ = mlx.mlx_array_free(wc);
            var v = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(v);
            try mlx.check(mlx.mlx_view(&v, wc, .uint32, l.s));
            try mlx.check(mlx.mlx_array_eval(v));
            return l.own(v);
        }
        return l.keep(w);
    }

    fn linear(l: *Loader, base: []const u8, in_dim: u32, pre_transpose: bool) !Linear {
        var buf: [256]u8 = undefined;
        const w = try l.need(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
        const sc = try l.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}));
        const bi = try l.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}));
        if (sc.ctx == null) {
            const w_nk = try l.keep(w);
            if (!pre_transpose) return .{ .w = w_nk, .w_nk = w_nk };
            var wt = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_swapaxes(&wt, w_nk, -1, -2, l.s));
            return .{ .w = try l.own(wt), .w_nk = w_nk };
        }
        const wu = try l.packAsU32(w);
        const qp = try resolveQuantGeometry(l.c, wu, sc, bi, in_dim);
        return .{
            .w = wu,
            .s = try l.keep(sc),
            .b = try l.keep(bi),
            .bits = qp.bits,
            .group_size = qp.group_size,
            .mode = qp.mode,
        };
    }

    fn sameShape(a: Array, b: Array) bool {
        const sa = mlx.getShape(a);
        const sb = mlx.getShape(b);
        if (sa.len != sb.len) return false;
        for (sa, sb) |da, db| if (da != db) return false;
        return true;
    }

    /// Concatenates 2D row banks, evaluates once, and swaps each source entry to a zero-copy row view
    /// so the original separate weight buffers are released immediately (zero extra steady-state RAM).
    fn concatAndReplace(l: *Loader, origs: []const Array, parts: []const Array) !Array {
        const joined = try array.concatRows(parts, l.s);
        errdefer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_array_eval(joined));
        const jsh = mlx.getShape(joined);
        if (jsh.len == 2) {
            var row: c_int = 0;
            for (origs, parts, 0..) |orig, part, idx| {
                const p_rows = mlx.getShape(part)[0];
                defer row += p_rows;
                if (orig.ctx == null) continue;
                const seen = for (origs[0..idx]) |prev| {
                    if (prev.ctx == orig.ctx) break true;
                } else false;
                if (seen) continue;
                var view = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(
                    &view,
                    joined,
                    &[_]c_int{ row, 0 },
                    2,
                    &[_]c_int{ row + p_rows, jsh[1] },
                    2,
                    &[_]c_int{ 1, 1 },
                    2,
                    l.s,
                ));
                if (mlx.mlx_array_dtype(view) == mlx.mlx_array_dtype(orig) and
                    sameShape(view, orig) and
                    l.src.replaceTensor(.{ .ctx = orig.ctx }, .{ .ctx = view.ctx }))
                {
                    continue;
                }
                _ = mlx.mlx_array_free(view);
                _ = l.src.releaseTensor(.{ .ctx = orig.ctx });
            }
        }
        return l.own(joined);
    }

    /// Fuses up to 6 projections sharing the same input into a single row-concatenated Linear when all
    /// parts share identical dense dtype or identical quantization parameters. Returns null on mixed formats.
    fn fuseLinears(l: *Loader, bases: []const []const u8, in_dim: u32) !?Linear {
        const max_parts = 6;
        if (bases.len == 0 or bases.len > max_parts) return null;
        var ws: [max_parts]Array = undefined;
        var scs: [max_parts]Array = undefined;
        var bis: [max_parts]Array = undefined;
        var buf: [256]u8 = undefined;

        for (bases, 0..) |base, i| {
            ws[i] = try l.need(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
            scs[i] = try l.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}));
            bis[i] = try l.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}));
        }

        const is_quant = scs[0].ctx != null;
        const has_bias = bis[0].ctx != null;
        const dt0 = mlx.mlx_array_dtype(ws[0]);
        for (1..bases.len) |i| {
            if ((scs[i].ctx != null) != is_quant) return null;
            if ((bis[i].ctx != null) != has_bias) return null;
            if (mlx.mlx_array_dtype(ws[i]) != dt0) return null;
        }

        if (!is_quant) {
            const w_nk = try l.concatAndReplace(ws[0..bases.len], ws[0..bases.len]);
            var wt = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_swapaxes(&wt, w_nk, -1, -2, l.s));
            return .{ .w = try l.own(wt), .w_nk = w_nk };
        }

        // Quantized fusion: unpack uint8 -> uint32 if needed and verify identical geometry across all parts.
        var packed_ws: [max_parts]Array = undefined;
        var tmp_free: [max_parts]bool = @splat(false);
        defer for (0..bases.len) |i| if (tmp_free[i]) {
            _ = mlx.mlx_array_free(packed_ws[i]);
        };
        var qp0: QuantGeometry = undefined;
        for (0..bases.len) |i| {
            if (mlx.mlx_array_dtype(ws[i]) == .uint8) {
                const wc = try array.materializedOwnedCopy(l.s, ws[i]);
                defer _ = mlx.mlx_array_free(wc);
                var v = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(v);
                try mlx.check(mlx.mlx_view(&v, wc, .uint32, l.s));
                try mlx.check(mlx.mlx_array_eval(v));
                packed_ws[i] = v;
                tmp_free[i] = true;
            } else {
                packed_ws[i] = ws[i];
            }
            const qp = try resolveQuantGeometry(l.c, packed_ws[i], scs[i], bis[i], in_dim);
            if (i == 0) {
                qp0 = qp;
            } else if (qp.bits != qp0.bits or qp.group_size != qp0.group_size or qp.mode != qp0.mode) {
                return null;
            }
        }

        const w_cat = try l.concatAndReplace(ws[0..bases.len], packed_ws[0..bases.len]);
        const s_cat = try l.concatAndReplace(scs[0..bases.len], scs[0..bases.len]);
        const b_cat: Array = if (has_bias) try l.concatAndReplace(bis[0..bases.len], bis[0..bases.len]) else .{};
        return .{
            .w = w_cat,
            .s = s_cat,
            .b = b_cat,
            .bits = qp0.bits,
            .group_size = qp0.group_size,
            .mode = qp0.mode,
        };
    }

    fn expertStack(l: *Loader, base: []const u8, in_dim: u32) !ExpertStack {
        var buf: [256]u8 = undefined;
        const w = try l.need(try std.fmt.bufPrint(&buf, "{s}.weight", .{base}));
        const sc = try l.get(try std.fmt.bufPrint(&buf, "{s}.scales", .{base}));
        const bi = try l.get(try std.fmt.bufPrint(&buf, "{s}.biases", .{base}));
        if (sc.ctx == null) {
            var wt = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_swapaxes(&wt, w, -1, -2, l.s));
            return .{ .w = try l.own(wt) };
        }
        const wu = try l.packAsU32(w);
        const qp = try resolveQuantGeometry(l.c, wu, sc, bi, in_dim);
        return .{
            .w = wu,
            .s = try l.keep(sc),
            .b = try l.keep(bi),
            .bits = qp.bits,
            .group_size = qp.group_size,
            .mode = qp.mode,
        };
    }

    fn wideConn(l: *Loader, base: []const u8) !WideConn {
        var buf: [256]u8 = undefined;
        return .{
            .read_logit = try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.reader.read_logit", .{base}), false),
            .write_logit = try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.writer.write_logit", .{base}), false),
            .ret_logit = try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.writer.discount.retention_logit", .{base}), false),
        };
    }

    fn conv2d(l: *Loader, raw: Array, k_dim: c_int) !Array {
        const sh = mlx.getShape(raw);
        if (sh.len == 2 and sh[1] == k_dim) return l.keep(raw);
        if (sh.len == 3) {
            var r = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(r);
            if (sh[1] == 1 and sh[2] == k_dim) {
                try mlx.check(mlx.mlx_reshape(&r, raw, &[_]c_int{ sh[0], k_dim }, 2, l.s));
            } else if (sh[2] == 1 and sh[1] == k_dim) {
                try mlx.check(mlx.mlx_reshape(&r, raw, &[_]c_int{ sh[0], k_dim }, 2, l.s));
            } else return error.InvalidConvShape;
            const out = try l.own(try array.materializedOwnedCopy(l.s, r));
            try mlx.check(mlx.mlx_array_eval(out));
            return out;
        }
        return error.InvalidConvShape;
    }

    fn gdp(l: *Loader, sublayer: u32) !GdpLayer {
        const c = l.c;
        var base_buf: [128]u8 = undefined;
        const base = try std.fmt.bufPrint(&base_buf, "layers.{d}.attention", .{sublayer});
        var buf: [256]u8 = undefined;

        const k_dim: c_int = @intCast(c.gdp_conv_kernel_size);
        const qc = try l.conv2d(try l.need(try std.fmt.bufPrint(&buf, "{s}.q_conv1d.weight", .{base})), k_dim);
        const kc = try l.conv2d(try l.need(try std.fmt.bufPrint(&buf, "{s}.k_conv1d.weight", .{base})), k_dim);
        const vc = try l.conv2d(try l.need(try std.fmt.bufPrint(&buf, "{s}.v_conv1d.weight", .{base})), k_dim);
        const conv_w = try l.own(try array.concatRows(&.{ qc, kc, vc }, l.s));
        try mlx.check(mlx.mlx_array_eval(conv_w));

        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        var b3: [192]u8 = undefined;
        var b4: [192]u8 = undefined;
        var b5: [192]u8 = undefined;
        const names = [_][]const u8{
            try std.fmt.bufPrint(&b0, "{s}.wq", .{base}),
            try std.fmt.bufPrint(&b1, "{s}.wk", .{base}),
            try std.fmt.bufPrint(&b2, "{s}.wv", .{base}),
            try std.fmt.bufPrint(&b3, "{s}.wo_gate", .{base}),
            try std.fmt.bufPrint(&b4, "{s}.w_decay", .{base}),
            try std.fmt.bufPrint(&b5, "{s}.w_beta", .{base}),
        };
        const fused = try l.fuseLinears(&names, c.hidden_size);

        var layer: GdpLayer = .{
            .w_in = fused,
            .wo = try l.linear(try std.fmt.bufPrint(&buf, "{s}.wo", .{base}), c.gdp_n_heads * c.gdp_v_head_dim, true),
            .conv_w = conv_w,
            .a_log = try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.decay.A_log", .{base}), false),
            .dt_bias = try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.decay.dt_bias", .{base}), false),
            .o_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.o_norm.weight", .{base})),
        };
        if (fused == null) {
            layer.wq = try l.linear(names[0], c.hidden_size, true);
            layer.wk = try l.linear(names[1], c.hidden_size, true);
            layer.wv = try l.linear(names[2], c.hidden_size, true);
            layer.wo_gate = try l.linear(names[3], c.hidden_size, true);
            layer.w_decay = try l.linear(names[4], c.hidden_size, true);
            layer.w_beta = try l.linear(names[5], c.hidden_size, true);
        }
        return layer;
    }

    fn dsa(l: *Loader, base: []const u8, has_indexer: bool) !DsaLayer {
        const c = l.c;
        var buf: [256]u8 = undefined;
        var idx: ?Indexer = null;
        if (has_indexer) {
            var ib0: [192]u8 = undefined;
            var ib1: [192]u8 = undefined;
            const idx_names = [_][]const u8{
                try std.fmt.bufPrint(&ib0, "{s}.indexer.wk", .{base}),
                try std.fmt.bufPrint(&ib1, "{s}.indexer.weights_proj", .{base}),
            };
            const wk_wp = try l.fuseLinears(&idx_names, c.hidden_size);
            var ix: Indexer = .{
                .q_input_norm_w = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.q_input_norm.weight", .{base})),
                .q_input_norm_b = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.q_input_norm.bias", .{base})),
                .k_norm_w = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.k_norm.weight", .{base})),
                .k_norm_b = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.indexer.k_norm.bias", .{base})),
                .wq_b = try l.linear(try std.fmt.bufPrint(&buf, "{s}.indexer.wq_b", .{base}), c.hidden_size, true),
                .wk_wp = wk_wp,
            };
            if (wk_wp == null) {
                ix.wk = try l.linear(idx_names[0], c.hidden_size, true);
                ix.weights_proj = try l.linear(idx_names[1], c.hidden_size, true);
            }
            idx = ix;
        }
        var b0: [192]u8 = undefined;
        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        const qkv_names = [_][]const u8{
            try std.fmt.bufPrint(&b0, "{s}.wq", .{base}),
            try std.fmt.bufPrint(&b1, "{s}.wk", .{base}),
            try std.fmt.bufPrint(&b2, "{s}.wv", .{base}),
        };
        const w_qkv = try l.fuseLinears(&qkv_names, c.hidden_size);
        var out: DsaLayer = .{
            .w_qkv = w_qkv,
            .wo = try l.linear(try std.fmt.bufPrint(&buf, "{s}.wo", .{base}), c.num_attention_heads * c.head_dim, true),
            .indexer = idx,
        };
        if (w_qkv == null) {
            out.wq = try l.linear(qkv_names[0], c.hidden_size, true);
            out.wk = try l.linear(qkv_names[1], c.hidden_size, true);
            out.wv = try l.linear(qkv_names[2], c.hidden_size, true);
        }
        return out;
    }

    fn denseFfn(l: *Loader, base: []const u8) !DenseFfn {
        const c = l.c;
        var buf: [256]u8 = undefined;
        return .{
            .w1 = try l.linear(try std.fmt.bufPrint(&buf, "{s}.w1", .{base}), c.hidden_size, true),
            .w2 = try l.linear(try std.fmt.bufPrint(&buf, "{s}.w2", .{base}), c.intermediate_size, true),
        };
    }

    fn shortcutMoe(l: *Loader, base: []const u8, has_reader: bool, has_shortcut_norm: bool, moe_ordinal: ?u32) !ShortcutMoe {
        const c = l.c;
        var buf: [256]u8 = undefined;
        var out: ShortcutMoe = .{
            .shortcut_reader = if (has_reader) try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.shortcut_moe_reader.read_logit", .{base}), false) else .{},
            .shortcut_norm = if (has_shortcut_norm) try l.tensor(try std.fmt.bufPrint(&buf, "{s}.shortcut_moe_pre_norm.weight", .{base})) else .{},
            .gate_w = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.gate.weight", .{base})),
            .router_biases = if (c.use_load_balancing_bias)
                try l.f32Tensor(try std.fmt.bufPrint(&buf, "{s}.router_biases", .{base}), false)
            else
                .{},
            .down_proj = try l.linear(try std.fmt.bufPrint(&buf, "{s}.routed_expert_down_proj", .{base}), c.hidden_size, true),
            .latent_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.routed_expert_norm.weight", .{base})),
            .up_proj = try l.linear(try std.fmt.bufPrint(&buf, "{s}.routed_expert_up_proj", .{base}), c.moe_latent_size, true),
        };
        errdefer if (out.bg4) |*bg| bg.deinit();
        if (moe_ordinal) |ord| {
            if (c.bg4_enabled) {
                out.bg4 = try bg4_v3.loadLayer(l.src, c, l.owned, l.prefix, base, ord);
                l.bg4_layouts[@intFromBool(out.bg4.?.table.ctx != null)] = true;
            }
        }
        if (out.bg4 == null) {
            out.experts_w1 = try l.expertStack(try std.fmt.bufPrint(&buf, "{s}.experts.w1", .{base}), c.moe_latent_size);
            out.experts_w2 = try l.expertStack(try std.fmt.bufPrint(&buf, "{s}.experts.w2", .{base}), c.moe_intermediate_size);
        }
        if (c.num_shared_experts > 0) {
            out.shared_w1 = try l.linear(try std.fmt.bufPrint(&buf, "{s}.shared_experts.w1", .{base}), c.hidden_size, true);
            out.shared_w2 = try l.linear(try std.fmt.bufPrint(&buf, "{s}.shared_experts.w2", .{base}), c.moe_intermediate_size * c.num_shared_experts, true);
        }
        return out;
    }

    fn mtpHead(l: *Loader) !?MtpHead {
        const c = l.c;
        if (!c.has_mtp) return null;
        if ((try l.get("mtp_linear.weight")).ctx == null) return null;

        const layers = try gpa.alloc(MtpLayer, c.mtp_n_layers);
        errdefer gpa.free(layers);
        var buf: [256]u8 = undefined;
        var base_buf: [128]u8 = undefined;
        for (layers, 0..) |*ml, i| {
            const base = try std.fmt.bufPrint(&base_buf, "mtp_layers.{d}", .{i});
            ml.* = .{
                .attn_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.attention_norm.weight", .{base})),
                .ffn_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.ffn_norm.weight", .{base})),
                .dsa = try l.dsa(try std.fmt.bufPrint(&buf, "{s}.attention", .{base}), true),
                .ffn = if (c.mtp_is_moe)
                    .{ .moe = try l.shortcutMoe(base, false, c.mtp_shortcut_moe, null) }
                else
                    .{ .dense = try l.denseFfn(try std.fmt.bufPrint(&buf, "{s}.ffn.ffn", .{base})) },
            };
        }
        return .{
            .norm_e = try l.tensor("mtp_norm_e.weight"),
            .norm_h = try l.tensor("mtp_norm_h.weight"),
            .norm = try l.tensor("mtp_norm.weight"),
            .linear = try l.linear("mtp_linear", c.hidden_size * 2, true),
            .layers = layers,
        };
    }
};

fn detectPrefix(src: *const quant_abi.Source, hint: []const u8) []const u8 {
    if (hint.len > 0) {
        var buf: [128]u8 = undefined;
        if (std.fmt.bufPrint(&buf, "{s}.tok_embeddings.weight", .{hint})) |k| {
            if (src.tensor(k).ctx != null) return hint;
        } else |_| {}
    }
    if (src.tensor("tok_embeddings.weight").ctx != null) return "";
    if (src.tensor("model.tok_embeddings.weight").ctx != null) return "model";
    return hint;
}

pub fn load(ctx: *const abi.LoadCtx) !*Model {
    const src = ctx.weights orelse return error.UnsupportedWeightSource;
    const c = config.of(ctx.parsed);
    const s: Stream = if (ctx.stream.ctx != null) .{ .ctx = ctx.stream.ctx } else mlx.gpuStream();

    const m = try gpa.create(Model);
    errdefer gpa.destroy(m);

    var owned: std.ArrayList(Array) = .empty;
    errdefer {
        for (owned.items) |a| {
            if (a.ctx != null) _ = mlx.mlx_array_free(a);
        }
        owned.deinit(gpa);
    }

    var l: Loader = .{
        .src = src,
        .c = c,
        .s = s,
        .prefix = detectPrefix(src, c.weight_prefix),
        .owned = &owned,
    };

    const embed = try l.linear("tok_embeddings", c.hidden_size, false);
    const final_norm = try l.tensor("norm.weight");
    const readout_logit = try l.f32Tensor("wide_residual_readout.read_logit", false);
    const head = if (c.tie_word_embeddings) embed else try l.linear("output", c.hidden_size, false);

    const blocks = try gpa.alloc(Block, c.num_blocks);
    var built_blocks: usize = 0;
    errdefer {
        for (blocks[0..built_blocks]) |*blk| {
            if (blk.ffn == .moe) {
                if (blk.ffn.moe.bg4) |*bg| bg.deinit();
            }
        }
        gpa.free(blocks);
    }

    var buf: [256]u8 = undefined;
    var base_buf: [128]u8 = undefined;
    var moe_ordinal: u32 = 0;
    for (blocks, 0..) |*blk, bi| {
        const sp = c.blocks[bi];
        const m_base = try std.fmt.bufPrint(&base_buf, "layers.{d}", .{sp.sublayer_idx});
        blk.* = .{
            .spec = sp,
            .attn_conn = try l.wideConn(try std.fmt.bufPrint(&buf, "{s}.attention_connection", .{m_base})),
            .attn_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.attention_norm.weight", .{m_base})),
            .mixer = if (sp.is_linear)
                .{ .gdp = try l.gdp(sp.sublayer_idx) }
            else
                .{ .dsa = try l.dsa(try std.fmt.bufPrint(&buf, "{s}.attention", .{m_base}), sp.has_indexer) },
        };
        if (sp.ffn != .none) {
            var f_base_buf: [128]u8 = undefined;
            const f_base = try std.fmt.bufPrint(&f_base_buf, "layers.{d}", .{sp.ffn_sublayer_idx});
            blk.ffn_conn = try l.wideConn(try std.fmt.bufPrint(&buf, "{s}.ffn_connection", .{f_base}));
            blk.ffn_norm = try l.tensor(try std.fmt.bufPrint(&buf, "{s}.ffn_norm.weight", .{f_base}));
            blk.ffn = switch (sp.ffn) {
                .none => .none,
                .dense => .{ .dense = try l.denseFfn(try std.fmt.bufPrint(&buf, "{s}.ffn.ffn", .{f_base})) },
                .moe => blk_moe: {
                    const ord = moe_ordinal;
                    moe_ordinal += 1;
                    break :blk_moe .{ .moe = try l.shortcutMoe(f_base, true, true, ord) };
                },
            };
        }
        built_blocks = bi + 1;
    }

    const mtp = try l.mtpHead();
    errdefer if (mtp) |mt| gpa.free(mt.layers);

    m.* = .{
        .c = c,
        .caps = ctx.parsed.caps,
        .s = s,
        .owned = owned,
        .embed = embed,
        .final_norm = final_norm,
        .readout_logit = readout_logit,
        .head = head,
        .blocks = blocks,
        .mtp = mtp,
        .mtp_ready = mtp != null,
        .trial_qmv = env.one(.MLX_SERVE_NEMOCHONK_MXFP8_QMV),
    };
    for (l.bg4_layouts, 0..) |present, i| {
        if (!present) continue;
        const is_ragged = i != 0;
        const ksc6 = bg4_v3.ksc6Mode(c.moe_latent_size, c.moe_intermediate_size, is_ragged);
        log.info("[nemochonk] BG4 KSC6 mode={s} ({s}) L={d} U={d} ragged={}\n", .{
            if (ksc6.fast) "fast" else "legacy", @tagName(ksc6.source), c.moe_latent_size, c.moe_intermediate_size, is_ragged,
        });
    }
    return m;
}

test "nemochonk mxfp8 dispatch only trials wide M=3,4 on NAX" {
    for ([_]c_int{ 1024, 4096, 5632, 7168, 8192, 22528 }) |k| {
        for (0..10) |i| {
            const rows: c_int = @intCast(i);
            const wide = k == 5632 or k == 7168 or k == 22528;
            const baseline: Mxfp8Path = if (rows >= 3 and rows <= 8) .mlx else .sdk;
            try std.testing.expectEqual(baseline, mxfp8Path(rows, k, true, false));
            try std.testing.expectEqual(if (wide and (rows == 3 or rows == 4)) Mxfp8Path.trial else baseline, mxfp8Path(rows, k, true, true));
            for ([_]bool{ false, true }) |trial| {
                const portable: Mxfp8Path = if (rows >= 5 and rows <= 8) .mlx else .sdk;
                try std.testing.expectEqual(portable, mxfp8Path(rows, k, false, trial));
            }
        }
    }
}

test "nemochonk quantized head preserves a sub-bf16 logit gap for decode, verify and wide rows" {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    // 256 and 257 tie when the dot is rounded to bf16 before its final cast.
    var packed_w: [32 * 64]u32 = @splat(0x01010101);
    packed_w[64] += 1;
    const w = mlx.mlx_array_new_data(&packed_w, &.{ 32, 64 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(w);
    const ones: [32 * 4]u16 = @splat(0x3f80);
    const zeros: [32 * 4]u16 = @splat(0);
    const scales = mlx.mlx_array_new_data(&ones, &.{ 32, 4 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(scales);
    const biases = mlx.mlx_array_new_data(&zeros, &.{ 32, 4 }, 2, .bfloat16);
    defer _ = mlx.mlx_array_free(biases);
    var cfg: config.Config = .{};
    var m: Model = undefined;
    m.c = &cfg;
    m.s = s;
    m.head = .{ .w = w, .s = scales, .b = biases, .bits = 8, .group_size = 64 };
    const input: [65 * 256]u16 = @splat(0x3f80);
    for ([_]c_int{ 1, 2, 3, 8, 9, 16, 17, 32, 33, 64, 65 }) |rows| {
        const x = mlx.mlx_array_new_data(&input, &.{ 1, rows, 256 }, 3, .bfloat16);
        defer _ = mlx.mlx_array_free(x);
        for ([_]bool{ false, true }) |wide| {
            cfg.unemb_logits_in_fp32 = wide;
            const out = try m.lmHead(x);
            defer _ = mlx.mlx_array_free(out);
            try std.testing.expectEqualSlices(c_int, &.{ 1, rows, 32 }, mlx.getShape(out));
            try std.testing.expectEqual(if (wide) mlx.mlx_dtype.float32 else .bfloat16, mlx.mlx_array_dtype(out));
            try mlx.check(mlx.mlx_array_eval(out));
            if (wide) {
                const vals = mlx.mlx_array_data_float32(out).?;
                for (0..@intCast(rows)) |r| {
                    try std.testing.expectEqual(@as(f32, 256), vals[32 * r]);
                    try std.testing.expectEqual(@as(f32, 257), vals[32 * r + 1]);
                }
            }
        }
    }
}

test "nemochonk FP32 head dispatch requires Metal and affine weights" {
    try std.testing.expect(useF32Head(.affine, true));
    try std.testing.expect(!useF32Head(.affine, false));
    for ([_]QuantMode{ .mxfp8, .mxfp4, .nvfp4 }) |mode| {
        try std.testing.expect(!useF32Head(mode, true));
        try std.testing.expect(!useF32Head(mode, false));
    }
}
