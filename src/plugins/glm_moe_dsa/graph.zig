//! GLM-5.3's trunk in MLX ops (`deepseek_v41_ops.MlxOps`), op for op the reference `glm_moe_dsa.py`: the quantized
//! embedding, RMSNorm, MLA with the latent cache (the prompt path expands the latent per head through `embed_q` /
//! `unembed_out`; a one-row forward absorbs them into the query and the output), the interleaved rope, the lightning
//! indexer (fp32 scores, relu, the head weights at `n_heads^-0.5 * head_dim^-0.5`, the top `index_topk` keys; bypassed
//! while the keys fit it), its selection carried from each full layer to the shared layers after it within one forward,
//! the sigmoid router with its correction bias (fp32, top-k, normalized, scaled), the dense MLPs, the shared expert, the
//! final norm and the quantized head. The routed experts are the driver's (`glm_moe_dsa_experts`): this file hands
//! it the MoE input, the routed ids and their weights and adds what it returns. On the DSA kernels (`Routes.dsa`) a
//! prompt's attention runs in spans (`glm_moe_dsa.promptSpanRows`): the indexer's scores on the tensor units, each
//! row's top `index_topk` keys kept as ids, and the absorbed attention over exactly those keys (the reference's L == 1
//! form, its scores and softmax over the selected keys only). Elsewhere it runs the reference's prompt form in query
//! blocks whose score arrays stay under `glm_moe_dsa.score_budget_bytes`. The draft lane's verify (`Want.verify`) runs
//! the projections and the experts over all its rows and the attention one row at a time, row i over the keys up to its
//! own position with its own selection, as a serial step runs it: on MLX's CPU its rows' logits equal the serial steps'.
//! On the GPU MLX's product of several rows has other sums than its one-row product, so with `Routes.row_exact` (the
//! module's, whenever the lane drafts) the verify is row-exact (`rowexact.zig`): each projection of several rows on
//! `glm_moe_dsa_vqmv` or row by row, the indexer's selection, the router and the routed and shared experts per row as
//! a serial step runs them; every row's logits are then the serial step's bits.
//! A projection may be dense (`QLinear.dense`, the MTP layer's BF16 tensors as published).

const std = @import("std");
const env = @import("mlx_host").env;
const mlx = @import("sdk").mlx;
const sdk = @import("sdk");
const ops = @import("rt/streamed/ops.zig");
const glm = @import("glm_moe_dsa.zig");
const cache_mod = @import("cache.zig");
const pt = @import("prefill_timers.zig");
const expert_policy = @import("rt/streamed/sdk_ext.zig").expert.policy;
/// The host's DeepSeek sparse attention kernels (the indexer's scores, the latent attention over selected rows): GLM-5.3's
/// own need of the host surface, not the SDK's.
const host_caps = @import("rt/streamed/host_caps.zig");
const dsa = if (host_caps.dsa_nax) @import("mlx_host").dsa_nax else @compileError("glm_moe_dsa: this host exports no dsa_nax (host_caps): the reference must sit behind host_caps.glm");
const topk_mod = @import("topk.zig");
const trunk_kernels = @import("trunk_kernels.zig");
const router_mod = @import("router.zig");
const rowexact = @import("rowexact.zig");

/// The verify's row-exact projections while `forwardRows` runs a row-exact verify (`Routes.row_exact`); null
/// otherwise. A forward runs on one thread, and the module runs one forward at a time.
var row_exact: ?*const rowexact.RowExact = null;

pub fn setRowExact(re: ?*const rowexact.RowExact) void {
    row_exact = re;
}

pub const forwardBatchedSlots = @import("batch_forward.zig").forwardBatchedSlots;
pub const forwardBatchedSpans = @import("batch_forward.zig").forwardBatchedSpans;
pub const max_batch_rows = @import("batch_forward.zig").max_batch_rows;

pub const G = ops.MlxOps;
pub const T = G.T;
pub const Cache = cache_mod.Cache(G);

/// An affine projection (`nn.QuantizedLinear`; per head for `QuantizedMultiLinear`): its tensors and its bits. Bits 0:
/// a dense one (`nn.Linear`, mlx-lm's `MultiLinear`), the weight `[..., out, in]` as stored or a view of it, `s` / `b`
/// unread.
pub const QLinear = struct {
    w: T,
    s: T,
    b: T,
    bits: u32,

    pub fn dense(w: T) QLinear {
        return .{ .w = w, .s = w, .b = w, .bits = 0 };
    }
};
pub const Mlp = struct { gate: QLinear, up: QLinear, down: QLinear };
/// The indexer's projections: dense as stored (bits 0), or affine on a pack that quantized them
/// (`glm.Config.indexer_affine`), each through `ixLinear`.
pub const Indexer = struct { wq_b: QLinear, wk: QLinear, k_norm_w: T, k_norm_b: T, weights_proj: QLinear };
/// The router (`mlp.gate`) as stored, and its correction bias.
pub const Router = struct { w: T, bias: T };

pub const Layer = struct {
    input_norm: T,
    post_norm: T,
    q_a: QLinear,
    q_a_norm: T,
    q_b: QLinear,
    kv_a: QLinear,
    kv_a_norm: T,
    embed_q: QLinear,
    unembed_out: QLinear,
    o: QLinear,
    indexer: ?Indexer = null,
    dense: ?Mlp = null,
    router: ?Router = null,
    shared: ?Mlp = null,
    /// The routed layer's index in the bank (sparse layers).
    bank_layer: ?u32 = null,
};

/// The residents the trunk binds, handles into the host's weight map (never freed here).
pub const Weights = struct {
    embed: QLinear,
    norm: T,
    lm_head: QLinear,
    layers: []Layer,

    pub fn deinit(self: *Weights, a: std.mem.Allocator) void {
        a.free(self.layers);
        self.* = undefined;
    }

    /// Every resident by name (the shard headers were checked against the spec, `glm_moe_dsa.checkResidents`).
    pub fn bind(a: std.mem.Allocator, w: *const sdk.Weights, c: *const glm.Config, diag: ?*glm.Diag) !Weights {
        const layers = try a.alloc(Layer, c.n_layers);
        errdefer a.free(layers);
        var nb: [128]u8 = undefined;
        for (layers, 0..) |*lw, li| {
            const l: u32 = @intCast(li);
            const p = try std.fmt.bufPrint(&nb, "model.layers.{d}", .{l});
            var pb: [128]u8 = undefined;
            @memcpy(pb[0..p.len], p);
            const pre = pb[0..p.len];
            lw.* = .{
                .input_norm = try get(w, pre, "input_layernorm.weight", diag),
                .post_norm = try get(w, pre, "post_attention_layernorm.weight", diag),
                .q_a = try quant(w, c, pre, "self_attn.q_a_proj", diag),
                .q_a_norm = try get(w, pre, "self_attn.q_a_layernorm.weight", diag),
                .q_b = try quant(w, c, pre, "self_attn.q_b_proj", diag),
                .kv_a = try quant(w, c, pre, "self_attn.kv_a_proj_with_mqa", diag),
                .kv_a_norm = try get(w, pre, "self_attn.kv_a_layernorm.weight", diag),
                .embed_q = try quant(w, c, pre, "self_attn.embed_q", diag),
                .unembed_out = try quant(w, c, pre, "self_attn.unembed_out", diag),
                .o = try quant(w, c, pre, "self_attn.o_proj", diag),
            };
            if (c.isFull(l)) lw.indexer = .{
                .wq_b = try indexerProj(w, c, pre, "self_attn.indexer.wq_b", diag),
                .wk = try indexerProj(w, c, pre, "self_attn.indexer.wk", diag),
                .k_norm_w = try get(w, pre, "self_attn.indexer.k_norm.weight", diag),
                .k_norm_b = try get(w, pre, "self_attn.indexer.k_norm.bias", diag),
                .weights_proj = try indexerProj(w, c, pre, "self_attn.indexer.weights_proj", diag),
            };
            if (c.isSparse(l)) {
                lw.router = .{ .w = try get(w, pre, "mlp.gate.weight", diag), .bias = try get(w, pre, "mlp.gate.e_score_correction_bias", diag) };
                lw.shared = .{ .gate = try quant(w, c, pre, "mlp.shared_experts.gate_proj", diag), .up = try quant(w, c, pre, "mlp.shared_experts.up_proj", diag), .down = try quant(w, c, pre, "mlp.shared_experts.down_proj", diag) };
                lw.bank_layer = c.bankLayer(l);
            } else {
                lw.dense = .{ .gate = try quant(w, c, pre, "mlp.gate_proj", diag), .up = try quant(w, c, pre, "mlp.up_proj", diag), .down = try quant(w, c, pre, "mlp.down_proj", diag) };
            }
        }
        return .{ .embed = try quant(w, c, "", "model.embed_tokens", diag), .norm = try get(w, "", "model.norm.weight", diag), .lm_head = try quant(w, c, "", "lm_head", diag), .layers = layers };
    }

    fn get(w: *const sdk.Weights, prefix: []const u8, rest: []const u8, diag: ?*glm.Diag) !T {
        var buf: [192]u8 = undefined;
        const name = if (prefix.len == 0) rest else try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, rest });
        return w.need(name, diag, error.TensorMissing, "not in the loaded weights");
    }

    /// An indexer projection: affine where the pack quantized it (`glm.Config.indexer_affine`), else as stored.
    fn indexerProj(w: *const sdk.Weights, c: *const glm.Config, prefix: []const u8, rest: []const u8, diag: ?*glm.Diag) !QLinear {
        if (c.indexer_affine) return quant(w, c, prefix, rest, diag);
        var buf: [192]u8 = undefined;
        return QLinear.dense(try get(w, try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, rest }), "weight", diag));
    }

    fn quant(w: *const sdk.Weights, c: *const glm.Config, prefix: []const u8, rest: []const u8, diag: ?*glm.Diag) !QLinear {
        var buf: [192]u8 = undefined;
        const path = if (prefix.len == 0) rest else try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, rest });
        return .{ .w = try get(w, path, "weight", diag), .s = try get(w, path, "scales", diag), .b = try get(w, path, "biases", diag), .bits = c.quant.bitsOf(path) };
    }
};

// ── ops the trunk adds over the backend (each array joins the backend's scope) ──

fn adopt(g: *G, rc: c_int, r: mlx.mlx_array) !T {
    mlx.check(rc) catch |e| {
        _ = mlx.mlx_array_free(r);
        return e;
    };
    return g.adopt(r);
}

/// `mx.fast.rms_norm(x, w, eps)` (`nn.RMSNorm`).
pub fn rmsNorm(g: *G, x: T, w: T, eps: f32) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_fast_rms_norm(&r, x, w, eps, g.s), r);
}

/// `mx.fast.layer_norm(x, w, b, eps)` (`nn.LayerNorm`).
pub fn layerNorm(g: *G, x: T, w: T, b: T, eps: f32) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_fast_layer_norm(&r, x, w, b, eps, g.s), r);
}

/// `nn.RoPE(dims, traditional=True, base)` at position `offset` over x's second-to-last axis (the rows), the first
/// `dims` features rotated in interleaved pairs.
pub fn rope(g: *G, x: T, dims: u32, base: f32, offset: u32) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_fast_rope(&r, x, @intCast(dims), true, mlx.mlx_optional_float.some(base), 1.0, @intCast(offset), .{}, g.s), r);
}

/// `mx.fast.scaled_dot_product_attention(q, k, v, scale, mask)` with an additive array mask.
pub fn sdpa(g: *G, q: T, k: T, v: T, scale: f32, mask: T) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_fast_scaled_dot_product_attention(&r, q, k, v, scale, "array", mask, .{}, false, g.s), r);
}

/// `mx.put_along_axis(a, idx, values, axis)`.
pub fn putAlongAxis(g: *G, a: T, idx: T, values: T, axis: c_int) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_put_along_axis(&r, a, idx, values, axis, g.s), r);
}

pub fn qlinear(g: *G, x: T, q: QLinear) !T {
    if (row_exact) |re| if (rowexact.RowExact.multiRow(g, x)) return re.project(g, x, q.w, q.s, q.b, q.bits, true);
    if (q.bits == 0) return g.matmul(x, try swapLast(g, q.w));
    return g.quantizedMatmul(x, q.w, q.s, q.b, true, q.bits, glm.group_size, .affine);
}

pub fn qlinearAdd(g: *G, x: T, res: ?T, q: QLinear) !T {
    if (res) |r| {
        if (row_exact) |re| if (rowexact.RowExact.multiRow(g, x)) return re.projectAdd(g, x, r, q.w, q.s, q.b, q.bits, true);
        return g.add(r, try qlinear(g, x, q));
    }
    return qlinear(g, x, q);
}

/// The latent projections' other direction (`QuantizedMultiLinear(x, transpose=False)`).
fn qlinearT(g: *G, x: T, q: QLinear) !T {
    if (row_exact) |re| if (rowexact.RowExact.multiRow(g, x)) return re.project(g, x, q.w, q.s, q.b, q.bits, false);
    if (q.bits == 0) return g.matmul(x, q.w);
    return g.quantizedMatmul(x, q.w, q.s, q.b, false, q.bits, glm.group_size, .affine);
}

/// `nn.Linear` without bias, the weight as stored.
pub fn linear(g: *G, x: T, w: T) !T {
    return g.matmul(x, try g.transpose(w));
}

/// An indexer projection of `x`: `linear` over a dense weight (the graph every pack before the affine indexer ran),
/// `nn.QuantizedLinear`'s matmul over an affine one.
pub fn ixLinear(g: *G, x: T, q: QLinear) !T {
    if (row_exact) |re| if (rowexact.RowExact.multiRow(g, x)) return re.project(g, x, q.w, q.s, q.b, q.bits, true);
    if (q.bits == 0) return linear(g, x, q.w);
    return g.quantizedMatmul(x, q.w, q.s, q.b, true, q.bits, glm.group_size, .affine);
}

/// `x[..., lo:hi]` along the last axis.
pub fn lastSlice(g: *G, x: T, lo: c_int, hi: c_int) !T {
    const s = g.shapeOf(x);
    var start: [ops.max_dims]c_int = @splat(0);
    var stop: [ops.max_dims]c_int = undefined;
    const strides: [ops.max_dims]c_int = @splat(1);
    @memcpy(stop[0..s.n], s.slice());
    start[s.n - 1] = lo;
    stop[s.n - 1] = hi;
    return g.slice(x, start[0..s.n], stop[0..s.n], strides[0..s.n]);
}

/// `x[..., lo:hi, :]` along the second-to-last axis.
pub fn rowSlice(g: *G, x: T, lo: c_int, hi: c_int) !T {
    const s = g.shapeOf(x);
    var start: [ops.max_dims]c_int = @splat(0);
    var stop: [ops.max_dims]c_int = undefined;
    const strides: [ops.max_dims]c_int = @splat(1);
    @memcpy(stop[0..s.n], s.slice());
    start[s.n - 2] = lo;
    stop[s.n - 2] = hi;
    return g.slice(x, start[0..s.n], stop[0..s.n], strides[0..s.n]);
}

/// `x.swapaxes(-1, -2)`.
pub fn swapLast(g: *G, x: T) !T {
    const n = g.shapeOf(x).n;
    var axes: [ops.max_dims]c_int = undefined;
    for (0..n) |i| axes[i] = @intCast(i);
    axes[n - 1] = @intCast(n - 2);
    axes[n - 2] = @intCast(n - 1);
    return g.transposeAxes(x, axes[0..n]);
}

/// The causal mask of query rows `[q0, q0 + rows)` over keys `[0, keys)`: bool `[rows, keys]`.
fn causalMask(g: *G, q0: u32, rows: u32, keys: u32) !T {
    const qi = try g.reshape(try g.arange(@floatFromInt(q0), @floatFromInt(q0 + rows), 1, .int32), &.{ @intCast(rows), 1 });
    const ki = try g.reshape(try g.arange(0, @floatFromInt(keys), 1, .int32), &.{ 1, @intCast(keys) });
    return g.greaterEqual(qi, ki);
}

/// `mx.finfo(bfloat16).min`.
const bf16_min: f64 = -3.3895313892515355e38;

// ── the forward ──

/// One forward's query blocks (the same for every layer) and the selection each full layer leaves its shared layers:
/// per block its top-k key indices (kept: `[1, 1, rows, index_topk]` i32 in the reference's form, u32 where the top-k
/// kernel does not serve the shape; `[1, rows, index_topk]` i32 on the DSA kernels), or null where every causal key is
/// attended.
pub const Carry = struct {
    a: std.mem.Allocator,
    bounds: []u32,
    topk: []?T,
    /// Pre-packed `[rows, index_topk]` int32 view shared across full + shared layers (avoids 78x per-layer concat).
    topk_batch: ?T = null,

    /// `rows` query rows over at most `keys` keys: a prompt on the DSA kernels in spans of `glm.promptSpanRows`, else
    /// in blocks of `glm.queryBlockRows`.
    pub fn init(a: std.mem.Allocator, c: *const glm.Config, rows: u32, keys: u32, kernels: bool) !Carry {
        const step: u32 = @intCast(if (kernels and rows > 1) glm.promptSpanRows(c, rows, keys) else @min(rows, glm.queryBlockRows(@max(c.n_heads, c.index_n_heads), keys)));
        const n = (rows + step - 1) / step;
        const bounds = try a.alloc(u32, n + 1);
        errdefer a.free(bounds);
        for (bounds, 0..) |*b, i| b.* = @min(@as(u32, @intCast(i)) * step, rows);
        const topk = try a.alloc(?T, n);
        @memset(topk, null);
        return .{ .a = a, .bounds = bounds, .topk = topk };
    }

    /// One block per row (the verify's per-row attention).
    pub fn perRow(a: std.mem.Allocator, rows: u32) !Carry {
        const bounds = try a.alloc(u32, rows + 1);
        errdefer a.free(bounds);
        for (bounds, 0..) |*b, i| b.* = @intCast(i);
        const topk = try a.alloc(?T, rows);
        @memset(topk, null);
        return .{ .a = a, .bounds = bounds, .topk = topk };
    }

    pub fn deinit(self: *Carry, g: *G) void {
        if (self.topk_batch) |b| g.release(b);
        for (self.topk) |t| if (t) |x| g.release(x);
        self.a.free(self.topk);
        self.a.free(self.bounds);
    }

    pub fn nBlocks(self: *const Carry) usize {
        return self.topk.len;
    }

    fn set(self: *Carry, g: *G, i: usize, x: ?T) void {
        if (self.topk_batch) |b| {
            g.release(b);
            self.topk_batch = null;
        }
        if (self.topk[i]) |old| g.release(old);
        self.topk[i] = if (x) |v| g.keep(v) else null;
    }

    fn setBatch(self: *Carry, g: *G, x: ?T) void {
        if (self.topk_batch) |old| g.release(old);
        self.topk_batch = if (x) |v| g.keep(v) else null;
    }
};


/// The indexer of full layer `l` over the forward's rows: per query block the top `index_topk` keys by the fp32
/// score (relu'd per head, weighted by `weights_proj` at `n_heads^-0.5 * head_dim^-0.5`, summed over heads), masked
/// causally in a block of several rows (a one-row block's keys all precede its row); argpartition's ids in its order
/// (on the top-k kernels when the construction's route took them, `tk`: a block of several rows alone, the one-row
/// blocks of a verify in one launch, `topk_mod.max_rows` at a time; null: argpartition's own); null where the block's
/// keys fit `index_topk` (every causal key is attended). Kept in `carry`. One decode row on the fused decode route
/// (`tk.parallel`, `tk.head_sum`) takes the head sum in one launch and the parallel selection: the same scores' bits,
/// the same ids in the same order. `ik_f32`: the keys already in f32 (`Cache.indexF32View`: the same values, so the
/// same products), else they are converted here.
pub fn select(g: *G, c: *const glm.Config, ix: Indexer, x: T, iq: T, ik_all: T, ik_f32: ?T, start: u32, rows: u32, carry: *Carry, tk: ?*const topk_mod.Kernels) !void {
    const keys = start + rows;
    const topk = c.index_topk;
    if (keys <= topk) {
        for (0..carry.nBlocks()) |i| carry.set(g, i, null);
        return;
    }
    const ih: f64 = @floatFromInt(c.index_n_heads);
    const ihd: f64 = @floatFromInt(c.index_head_dim);
    const wts = try g.mul(try g.astype(try ixLinear(g, x, ix.weights_proj), .float32), try g.scalar(std.math.pow(f64, ih, -0.5) * std.math.pow(f64, ihd, -0.5), .float32));
    const k32 = ik_f32 orelse try g.astype(ik_all, .float32);
    var held: [topk_mod.max_rows]Held = undefined;
    var n_held: usize = 0;
    defer for (held[0..n_held]) |h| g.release(h.s);
    // A serial decode step; a verify's rows keep the op chain and the one launch for all its rows.
    const row_route: ?*const topk_mod.Kernels = if (rows == 1) tk else null;
    for (0..carry.nBlocks()) |i| {
        const b0 = carry.bounds[i];
        const b1 = carry.bounds[i + 1];
        const nb = start + b1;
        if (nb <= topk) {
            carry.set(g, i, null);
            continue;
        }
        const m = g.mark();
        defer g.resetTo(m);
        const qb = try g.astype(try rowSlice(g, iq, @intCast(b0), @intCast(b1)), .float32);
        var s = try g.matmul(qb, try swapLast(g, try rowSlice(g, k32, 0, @intCast(nb))));
        const wb = try g.slice(wts, &.{ @intCast(b0), 0 }, &.{ @intCast(b1), @intCast(c.index_n_heads) }, &.{ 1, 1 });
        if (row_route != null and row_route.?.head_sum) {
            s = try row_route.?.headSum(g, s, wb);
        } else {
            s = try g.maximum(s, try g.scalar(0, .float32));
            const w4 = try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, @intCast(c.index_n_heads), @intCast(b1 - b0), 1 });
            s = try g.sum(try g.mul(s, w4), 1, true);
        }
        const r: c_int = @intCast(b1 - b0);
        if (row_route != null and row_route.?.parallel and nb >= row_route.?.parallel_from) {
            carry.set(g, i, try g.reshape(try row_route.?.selectRow(g, s, topk), &.{ 1, 1, 1, @intCast(topk) }));
            continue;
        }
        if (r == 1) {
            held[n_held] = .{ .i = i, .s = g.keep(s) };
            n_held += 1;
            if (n_held == held.len) {
                try selectRows(g, topk, carry, held[0..n_held], tk);
                for (held[0..n_held]) |h| g.release(h.s);
                n_held = 0;
            }
            continue;
        }
        s = try g.where(try causalMask(g, start + b0, b1 - b0, nb), s, try g.scalar(-std.math.inf(f64), .float32));
        const idx = if (tk) |ks| try g.reshape(try ks.topk(g, try g.reshape(s, &.{ 1, r, @intCast(nb) }), topk), &.{ 1, 1, r, @intCast(topk) }) else blk: {
            const kth: c_int = @intCast(nb - topk);
            break :blk try lastSlice(g, try g.argpartition(s, kth, -1), kth, @intCast(nb));
        };
        carry.set(g, i, idx);
    }
    if (n_held > 0) try selectRows(g, topk, carry, held[0..n_held], tk);
}

/// Multi-row bf16 NAX indexer selection for decode / verify (`rows = 1..8`): computes `weights_proj` ONCE, scores
/// bf16 `ik_all` ONCE across all `rows` via `glm_moe_dsa_idx_score`, and picks top-k per row (single `topk` launch when
/// `start >= topk` and `L_kv < parallel_from`, else `selectRow` / `topkRows`).
fn selectNaxRows(g: *G, c: *const glm.Config, ix: Indexer, x: T, iq: T, ik_all: T, start: u32, rows: u32, carry: *Carry, tk: *const topk_mod.Kernels) !void {
    const keys = start + rows;
    const topk = c.index_topk;
    if (keys <= topk) {
        for (0..rows) |i| carry.set(g, i, null);
        return;
    }
    const ih: f64 = @floatFromInt(c.index_n_heads);
    const ihd: f64 = @floatFromInt(c.index_head_dim);
    const wts = try g.mul(try g.astype(try ixLinear(g, x, ix.weights_proj), .float32), try g.scalar(std.math.pow(f64, ih, -0.5) * std.math.pow(f64, ihd, -0.5), .float32));
    const scores = try tk.scoreRows(g, iq, wts, ik_all, start);
    const nkeys: u32 = @intCast(g.shapeOf(ik_all).dim(2));
    const kk: c_int = @intCast(topk);
    // Fast path: all rows need top-k and nkeys < parallel_from -> ONE single `topk` launch for all R rows.
    if (start >= topk and (!tk.parallel or nkeys < tk.parallel_from)) {
        const ids = try tk.topk(g, scores, topk);
        for (0..rows) |i| {
            const ri: c_int = @intCast(i);
            carry.set(g, i, try g.reshape(try g.slice(ids, &.{ 0, ri, 0 }, &.{ 1, ri + 1, kk }, &.{ 1, 1, 1 }), &.{ 1, 1, 1, kk }));
        }
        return;
    }
    var held: [topk_mod.max_rows]Held = undefined;
    var n_held: usize = 0;
    defer for (held[0..n_held]) |h| g.release(h.s);
    for (0..rows) |i| {
        const nb = start + @as(u32, @intCast(i)) + 1;
        if (nb <= topk) {
            carry.set(g, i, null);
            continue;
        }
        const ri: c_int = @intCast(i);
        const row_s = try g.reshape(try g.slice(scores, &.{ 0, ri, 0 }, &.{ 1, ri + 1, @intCast(nb) }, &.{ 1, 1, 1 }), &.{ 1, 1, 1, @intCast(nb) });
        if (tk.parallel and nb >= tk.parallel_from) {
            carry.set(g, i, try g.reshape(try tk.selectRow(g, row_s, topk), &.{ 1, 1, 1, kk }));
        } else {
            held[n_held] = .{ .i = i, .s = g.keep(row_s) };
            n_held += 1;
        }
    }
    if (n_held > 0) try selectRows(g, topk, carry, held[0..n_held], tk);
}

/// Bit-exact multi-row verify indexer selection when `fused_idx_score` is off: computes `weights_proj` ONCE (via vqmv),
/// then when `start >= topk` and `tk.head_sum` is available batches `iq @ k32^T` into ONE FP32 NAX matmul (reading `k32`
/// ONCE across all `R` rows!) + ONE `headSumMr` + ONE `topk` launch (bit-exact to serial decode); otherwise runs per-row.
fn selectVerifyExact(g: *G, c: *const glm.Config, ix: Indexer, x: T, wp_pre: ?T, iq: T, ik_all: T, ik_f32: ?T, start: u32, rows: u32, carry: *Carry, tk: ?*const topk_mod.Kernels) !void {
    const keys = start + rows;
    const topk = c.index_topk;
    if (keys <= topk) {
        for (0..rows) |i| carry.set(g, i, null);
        return;
    }
    const ih: f64 = @floatFromInt(c.index_n_heads);
    const ihd: f64 = @floatFromInt(c.index_head_dim);
    const wp_raw = wp_pre orelse try ixLinear(g, x, ix.weights_proj);
    const wts = try g.mul(try g.astype(wp_raw, .float32), try g.scalar(std.math.pow(f64, ih, -0.5) * std.math.pow(f64, ihd, -0.5), .float32));
    const k32 = ik_f32 orelse try g.astype(ik_all, .float32);
    if (tk != null and tk.?.head_sum and rows >= 2 and rows <= 8 and start >= topk) {
        const m = g.mark();
        defer g.resetTo(m);
        const total_k: u32 = start + rows;
        const iq32 = try g.reshape(try g.astype(iq, .float32), &.{ @intCast(c.index_n_heads * rows), @intCast(c.index_head_dim) });
        const k_slice = try g.reshape(try rowSlice(g, k32, 0, @intCast(total_k)), &.{ @intCast(total_k), @intCast(c.index_head_dim) });
        const s_all = try g.matmul(iq32, try swapLast(g, k_slice));
        const scores = try tk.?.headSumMr(g, s_all, wts, c.index_n_heads, rows, total_k, start);
        const kk: c_int = @intCast(topk);
        if (!tk.?.parallel or total_k < tk.?.parallel_from) {
            const ids = try tk.?.topk(g, scores, topk);
            for (0..rows) |i| {
                const ri: c_int = @intCast(i);
                carry.set(g, i, try g.reshape(try g.slice(ids, &.{ 0, ri, 0 }, &.{ 1, ri + 1, kk }, &.{ 1, 1, 1 }), &.{ 1, 1, 1, kk }));
            }
            carry.setBatch(g, try g.reshape(ids, &.{ @intCast(rows), kk }));
            return;
        }
        var row_ids: [8]T = undefined;
        for (0..rows) |i| {
            const ri: c_int = @intCast(i);
            const nb: c_int = @intCast(start + @as(u32, @intCast(i)) + 1);
            const row_s = try g.reshape(try g.slice(scores, &.{ 0, ri, 0 }, &.{ 1, ri + 1, nb }, &.{ 1, 1, 1 }), &.{ 1, 1, 1, nb });
            const r_id = try tk.?.selectRow(g, row_s, topk);
            row_ids[i] = try g.reshape(r_id, &.{ 1, kk });
            carry.set(g, i, try g.reshape(r_id, &.{ 1, 1, 1, kk }));
        }
        carry.setBatch(g, try g.concat(row_ids[0..rows], 0));
        return;
    }
    var held: [topk_mod.max_rows]Held = undefined;
    var n_held: usize = 0;
    defer for (held[0..n_held]) |h| g.release(h.s);
    for (0..rows) |i| {
        const nb = start + @as(u32, @intCast(i)) + 1;
        if (nb <= topk) {
            carry.set(g, i, null);
            continue;
        }
        const m = g.mark();
        defer g.resetTo(m);
        const r: c_int = @intCast(i);
        const qb = try g.astype(try rowSlice(g, iq, r, r + 1), .float32);
        var s = try g.matmul(qb, try swapLast(g, try rowSlice(g, k32, 0, @intCast(nb))));
        const wb = try g.slice(wts, &.{ r, 0 }, &.{ r + 1, @intCast(c.index_n_heads) }, &.{ 1, 1 });
        if (tk != null and tk.?.head_sum) {
            s = try tk.?.headSum(g, s, wb);
        } else {
            s = try g.maximum(s, try g.scalar(0, .float32));
            const w4 = try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, @intCast(c.index_n_heads), 1, 1 });
            s = try g.sum(try g.mul(s, w4), 1, true);
        }
        if (tk != null and tk.?.parallel and nb >= tk.?.parallel_from) {
            carry.set(g, i, try g.reshape(try tk.?.selectRow(g, s, topk), &.{ 1, 1, 1, @intCast(topk) }));
        } else {
            held[n_held] = .{ .i = i, .s = g.keep(s) };
            n_held += 1;
            if (n_held == held.len) {
                try selectRows(g, topk, carry, held[0..n_held], tk);
                for (held[0..n_held]) |h| g.release(h.s);
                n_held = 0;
            }
        }
    }
    if (n_held > 0) try selectRows(g, topk, carry, held[0..n_held], tk);
}

/// A one-row block's scores `[1, 1, 1, keys]` held for `selectRows`, and its block.
const Held = struct { i: usize, s: T };

/// The top `topk` ids of each held one-row block in one launch (`Kernels.topkRows`, the construction's route `tk`),
/// each block's `[1, 1, 1, topk]` int32 in `carry`; argpartition's per block without the kernels (`tk` null).
fn selectRows(g: *G, topk: u32, carry: *Carry, held: []const Held, tk: ?*const topk_mod.Kernels) !void {
    const m = g.mark();
    defer g.resetTo(m);
    var ss: [topk_mod.max_rows]T = undefined;
    for (held, 0..) |h, j| ss[j] = h.s;
    const k: c_int = @intCast(topk);
    if (tk) |ks| {
        const ids = try ks.topkRows(g, ss[0..held.len], topk);
        for (held, 0..) |h, j| {
            const jr: c_int = @intCast(j);
            carry.set(g, h.i, try g.reshape(try g.slice(ids, &.{ jr, 0 }, &.{ jr + 1, k }, &.{ 1, 1 }), &.{ 1, 1, 1, k }));
        }
    } else for (held) |h| {
        const nb = g.shapeOf(h.s).dim(-1);
        carry.set(g, h.i, try lastSlice(g, try g.argpartition(h.s, nb - k, -1), nb - k, nb));
    }
}

/// A layer's attention spans in flight, at most `cap` (`glm.attentionSpansInFlight` of its kind): each span's result is
/// committed as it is built (`commit`), and before the next span is built the oldest still in flight is waited for
/// (`admit`), so its transients (the indexer's scores over the keys, the latent attention's arrays) are back in MLX's
/// cache. The bill charges exactly this (`glm_moe_dsa_bill.PromptWave.spans`): the schedule bounds the spans' arrays on
/// any box, not the GPU's pace against the host's encode.
pub const SpanWindow = struct {
    cap: u32,
    ring: [glm.max_attention_spans_in_flight]T = undefined,
    head: u32 = 0,
    n: u32 = 0,

    pub fn of(full: bool, sparse: bool) SpanWindow {
        return .{ .cap = glm.attentionSpansInFlight(full, sparse) };
    }

    fn admit(w: *SpanWindow, g: *G) !void {
        if (w.n < w.cap) return;
        try g.evalAll(&.{w.ring[w.head]});
        w.head = (w.head + 1) % w.cap;
        w.n -= 1;
    }

    fn commit(w: *SpanWindow, g: *G, x: T) !void {
        try g.asyncEval(&.{x});
        w.ring[(w.head + w.n) % w.cap] = x;
        w.n += 1;
    }

    /// The window forgotten before its arrays' owners release them (none is waited for again).
    fn clear(w: *SpanWindow) void {
        w.head = 0;
        w.n = 0;
    }
};

/// `select` on the DSA kernels, a prompt's spans: the head-summed scores of each span's rows over the keys it reaches
/// on the tensor units (f32, the products of the same bf16 values accumulated in f32), the top `index_topk` kept as
/// i32 ids `[1, rows, index_topk]` (`glm_moe_dsa_topk`: argpartition's ids in its order); null where the span's keys
/// fit `index_topk`.
fn selectSpans(g: *G, c: *const glm.Config, ix: Indexer, x: T, iq: T, ik_all: T, start: u32, carry: *Carry, win: *SpanWindow, tk: ?*const topk_mod.Kernels) !void {
    const topk = c.index_topk;
    const ih: c_int = @intCast(c.index_n_heads);
    const ihd: c_int = @intCast(c.index_head_dim);
    const ihf: f64 = @floatFromInt(c.index_n_heads);
    const ihdf: f64 = @floatFromInt(c.index_head_dim);
    const wts = try g.mul(try g.astype(try ixLinear(g, x, ix.weights_proj), .float32), try g.scalar(std.math.pow(f64, ihf, -0.5) * std.math.pow(f64, ihdf, -0.5), .float32));
    // The kernel reads the queries row-major [1, rows, heads, head_dim] and the keys [1, keys, head_dim].
    const iq_rows = try g.transposeAxes(iq, &.{ 0, 2, 1, 3 });
    const ik = try g.reshape(ik_all, &.{ 1, g.shapeOf(ik_all).dim(2), ihd });
    for (0..carry.nBlocks()) |i| {
        const b0 = carry.bounds[i];
        const b1 = carry.bounds[i + 1];
        const nb = start + b1;
        if (nb <= topk) {
            carry.set(g, i, null);
            continue;
        }
        try win.admit(g);
        const m = g.mark();
        const r: c_int = @intCast(b1 - b0);
        const qb = try g.slice(iq_rows, &.{ 0, @intCast(b0), 0, 0 }, &.{ 1, @intCast(b1), ih, ihd }, &.{ 1, 1, 1, 1 });
        const wb = try g.reshape(try g.slice(wts, &.{ @intCast(b0), 0 }, &.{ @intCast(b1), ih }, &.{ 1, 1 }), &.{ 1, r, ih });
        const kb = try g.slice(ik, &.{ 0, 0, 0 }, &.{ 1, @intCast(nb), ihd }, &.{ 1, 1, 1 });
        const scores = try g.adopt((try dsa.indexerScores(g.s, qb, wb, kb, @intCast(start + b0), 1)) orelse return error.DsaKernelDeclined);
        // argpartition's ids in its order: on the top-k kernel where the construction's route took it.
        const idx = if (tk) |ks| try ks.topk(g, scores, topk) else blk: {
            const kth: c_int = @intCast(nb - topk);
            break :blk try g.astype(try lastSlice(g, try g.argpartition(scores, kth, -1), kth, @intCast(nb)), .int32);
        };
        carry.set(g, i, idx);
        try win.commit(g, carry.topk[i].?);
        g.resetTo(m);
    }
}

/// The prompt's attention on the DSA kernels, span by span: the query absorbed into the latent through `embed_q`, its
/// scores over the span's selected keys (the latent rows and their roped keys; every causal key where the span's keys
/// fit `index_topk`) and their softmax on the tensor units, the latent output back through `unembed_out`. `[1, heads,
/// rows, v_head_dim]`. When `deq_mla` is true on large prompt chunks (`rows >= 1024`), `embed_q` and `unembed_out`
/// are dequantized once per layer before the span loop and applied via batched BF16 `matmul`.
fn attendSpans(g: *G, c: *const glm.Config, lw: *const Layer, q_nope: T, q_pe: T, kv_all: T, pe_all: T, start: u32, scale: f32, carry: *Carry, win: *SpanWindow, deq_mla: bool) !T {
    const kvr: c_int = @intCast(c.kv_lora_rank);
    const rp: c_int = @intCast(c.qk_rope_head_dim);
    const total_rows: c_int = g.shapeOf(q_nope).dim(2);
    const use_deq = deq_mla and total_rows >= 1024;
    const eq_t: ?T = if (use_deq and lw.embed_q.bits > 0)
        try swapLast(g, try g.dequantizeWith(lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, glm.group_size, .affine))
    else
        null;
    const uo_t: ?T = if (use_deq and lw.unembed_out.bits > 0)
        try swapLast(g, try g.dequantizeWith(lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, glm.group_size, .affine))
    else
        null;
    var outs: std.ArrayList(T) = .empty;
    defer outs.deinit(carry.a);
    errdefer for (outs.items) |o| g.release(o);
    for (0..carry.nBlocks()) |i| {
        const b0 = carry.bounds[i];
        const b1 = carry.bounds[i + 1];
        const nb: c_int = @intCast(start + b1);
        const r: c_int = @intCast(b1 - b0);
        try win.admit(g);
        const m = g.mark();
        const qn_span = try rowSlice(g, q_nope, @intCast(b0), @intCast(b1));
        const q_lat = if (eq_t) |w| try g.matmul(qn_span, w) else try qlinear(g, qn_span, lw.embed_q);
        const qp = try rowSlice(g, q_pe, @intCast(b0), @intCast(b1));
        // Where the span's keys fit the top-k every causal key is attended: the kernel drops a key past its query.
        const idx = carry.topk[i] orelse try g.broadcastTo(try g.reshape(try g.arange(0, @floatFromInt(nb), 1, .int32), &.{ 1, 1, nb }), &.{ 1, r, nb });
        const lat = try g.slice(kv_all, &.{ 0, 0, 0, 0 }, &.{ 1, 1, nb, kvr }, &.{ 1, 1, 1, 1 });
        const pe = try g.slice(pe_all, &.{ 0, 0, 0, 0 }, &.{ 1, 1, nb, rp }, &.{ 1, 1, 1, 1 });
        const o_lat = try g.adopt((try dsa.sparseLatentRope(g.s, q_lat, qp, lat, pe, idx, scale)) orelse return error.DsaKernelDeclined);
        const o_span = if (uo_t) |w| try g.matmul(o_lat, w) else try qlinear(g, o_lat, lw.unembed_out);
        try outs.append(carry.a, g.keep(o_span));
        try win.commit(g, outs.items[outs.items.len - 1]);
        g.resetTo(m);
    }
    // The outputs leave this scope (joined, released): the window holds none of them past it.
    win.clear();
    if (outs.items.len == 1) return g.adopt(outs.items[0]);
    const out = try g.concat(outs.items, 2);
    for (outs.items) |o| g.release(o);
    outs.clearRetainingCapacity();
    return out;
}

/// Layer `lw`'s query over its input `x [rows, hidden]` (normed) at positions `[start, start + rows)`: the q latent
/// (the indexer's query input), per head the nope part and the roped part, and on a full layer the indexer's roped
/// query.
pub const Query = struct { qr: T, q_nope: T, q_pe: T, iq: ?T = null, q_nope_rm: bool = false };

pub fn queryOf(g: *G, c: *const glm.Config, lw: *const Layer, x: T, start: u32, rows: u32) !Query {
    const heads: c_int = @intCast(c.n_heads);
    const qhd: c_int = @intCast(c.qHeadDim());
    const nope: c_int = @intCast(c.qk_nope_head_dim);
    const n: c_int = @intCast(rows);
    const qr = try rmsNorm(g, try qlinear(g, x, lw.q_a), lw.q_a_norm, glm.latent_norm_eps);
    const q = try g.transposeAxes(try g.reshape(try qlinear(g, qr, lw.q_b), &.{ 1, n, heads, qhd }), &.{ 0, 2, 1, 3 });
    var out: Query = .{ .qr = qr, .q_nope = try lastSlice(g, q, 0, nope), .q_pe = try rope(g, try lastSlice(g, q, nope, qhd), c.qk_rope_head_dim, c.rope_theta, start) };
    if (lw.indexer) |ix| out.iq = try rope(g, try g.transposeAxes(try g.reshape(try ixLinear(g, qr, ix.wq_b), &.{ 1, n, @intCast(c.index_n_heads), @intCast(c.index_head_dim) }), &.{ 0, 2, 1, 3 }), c.qk_rope_head_dim, c.rope_theta, start);
    return out;
}

/// Layer `lw`'s new KV rows from `x [rows, hidden]` (normed) at `[start, start + rows)`: the normalized latent
/// `[1, rows, kv_lora_rank]`, the roped key `[1, rows, rope]` and, on a full layer, the indexer's roped key
/// `[1, rows, index_head_dim]`, in the cache's shapes.
pub const Keys = struct { latent: T, k_pe: T, index: ?T = null };

pub fn keysOf(g: *G, c: *const glm.Config, lw: *const Layer, x: T, start: u32, rows: u32) !Keys {
    const rd: u32 = c.qk_rope_head_dim;
    const rp: c_int = @intCast(rd);
    const kvr: c_int = @intCast(c.kv_lora_rank);
    const n: c_int = @intCast(rows);
    const ckv = try qlinear(g, x, lw.kv_a);
    const latent = try rmsNorm(g, try lastSlice(g, ckv, 0, kvr), lw.kv_a_norm, glm.latent_norm_eps);
    const k_pe = try rope(g, try g.reshape(try lastSlice(g, ckv, kvr, kvr + rp), &.{ 1, 1, n, rp }), rd, c.rope_theta, start);
    var out: Keys = .{ .latent = try g.reshape(latent, &.{ 1, n, kvr }), .k_pe = try g.reshape(k_pe, &.{ 1, n, rp }) };
    if (lw.indexer) |ix| {
        const ihd: c_int = @intCast(c.index_head_dim);
        const ik = try rope(g, try g.reshape(try layerNorm(g, try ixLinear(g, x, ix.wk), ix.k_norm_w, ix.k_norm_b, glm.index_norm_eps), &.{ 1, 1, n, ihd }), rd, c.rope_theta, start);
        out.index = try g.reshape(ik, &.{ 1, n, ihd });
    }
    return out;
}

/// One query row's absorbed attention (the reference's L == 1 form): the query through embed_q into the latent over
/// the keys `kv` / `pe` (`[1, 1, n, ·]`) or the `topk` rows of them, one shared key and value head, the output back
/// through unembed_out: `[1, heads, 1, v_head_dim]`.
pub fn absorbedRow(g: *G, c: *const glm.Config, lw: *const Layer, q_nope: T, q_pe: T, kv: T, pe: T, topk: ?T) !T {
    return qlinear(g, try absorbedLatent(g, c, try qlinear(g, q_nope, lw.embed_q), q_pe, kv, pe, topk), lw.unembed_out);
}

fn ensureContiguous(g: *G, x: T) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_contiguous(&r, x, false, g.s), r);
}

fn softmaxPrecise(g: *G, x: T) !T {
    var r = mlx.mlx_array_new();
    return adopt(g, mlx.mlx_softmax_axis(&r, x, -1, true, g.s), r);
}

/// Bit-exact zero-copy Metal 4 NAX sparse MLA decode for `rows` in `1..8` when all rows use top-k selection (`K_sel`
/// = 2048): runs `attn_qk_nax` (cloning MLX `steel_gemm_thin_nax` + bf16 PE add) -> 1 batched `softmax(precise=true)`
/// -> `attn_pv_nax` (cloning MLX `steel_gemm_splitk_nax` + accum), reading `kv_all`/`pe_all` zero-copy directly!
/// `q_lat` [R, 64, 512], `q_pe` [1, 64, R, 64], `idx_2d` [R, K_sel] (int32). Returns `o_lat` [R, 64, 512] (bf16).
pub fn exactNaxAbsorbedLatent(g: *G, c: *const glm.Config, bd: *const trunk_kernels.Bound, q_lat: T, q_pe: T, kv_all: T, pe_all: T, rows: u32, idx_2d: T) !T {
    const dt = g.dtypeOf(q_lat);
    const l_kv: u32 = @intCast(g.shapeOf(kv_all).dim(2));
    const k_sel: u32 = @intCast(g.shapeOf(idx_2d).dim(1));
    const scale32: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.qHeadDim()))));
    const scale_bits: i32 = @bitCast(scale32);
    const ql_c = try ensureContiguous(g, q_lat);
    const qp_c = try ensureContiguous(g, q_pe);
    const idx_i32 = if (g.dtypeOf(idx_2d) == .int32) idx_2d else try g.astype(idx_2d, .int32);
    const idx_c = try ensureContiguous(g, idx_i32);
    const qk_pv = [8]i32{ @intCast(rows), @intCast(k_sel), scale_bits, @intCast(l_kv), 0, 0, 0, 0 };
    const qk_pa = try g.hostArray(std.mem.sliceAsBytes(&qk_pv), &.{8}, .int32);
    var outs: [1]mlx.mlx_array = undefined;
    const qk_cfg = trunk_kernels.attnQkNaxLaunch(rows, c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim, k_sel, dt);
    try bd.apply(.glm_moe_dsa_attn_qk_nax, &.{ ql_c, qp_c, kv_all, pe_all, idx_c, qk_pa }, &qk_cfg, &outs);
    const scores = try g.adopt(outs[0]);
    const probs = try softmaxPrecise(g, scores);
    const pv_pv = [8]i32{ @intCast(rows), @intCast(k_sel), @intCast(l_kv), 0, 0, 0, 0, 0 };
    const pv_pa = try g.hostArray(std.mem.sliceAsBytes(&pv_pv), &.{8}, .int32);
    const pv_cfg = trunk_kernels.attnPvNaxLaunch(rows, c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim, dt);
    try bd.apply(.glm_moe_dsa_attn_pv_nax, &.{ probs, kv_all, idx_c, pv_pa }, &pv_cfg, &outs);
    return g.adopt(outs[0]);
}

/// Single-pass exact FP32 zero-copy sparse MLA decode for `rows` in `1..8` (`q_lat [rows, 64, 512]`,
/// `q_pe [1, 64, rows, 64]`, `kv_all [1, 1, L_kv, 512]`, `pe_all [1, 1, L_kv, 64]`). Returns `[rows, 64, 512]` (bf16).
/// Only small query/index arrays are ensured contiguous; `kv_all`/`pe_all` are read zero-copy directly from KV cache.
pub fn naxAbsorbedLatent(g: *G, c: *const glm.Config, bd: *const trunk_kernels.Bound, q_lat: T, q_pe: T, kv_all: T, pe_all: T, start: u32, rows: u32, idx_opt: ?T) !T {
    const dt = g.dtypeOf(q_lat);
    const l_kv: u32 = @intCast(g.shapeOf(kv_all).dim(2));
    const use_idx: i32 = if (idx_opt != null) 1 else 0;
    const scale32: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.qHeadDim()))));
    const scale_bits: i32 = @bitCast(scale32);
    const dummy_v: [8]i32 = @splat(0);
    const ql_c = try ensureContiguous(g, q_lat);
    const qp_c = try ensureContiguous(g, q_pe);
    const idx = if (idx_opt) |t| try ensureContiguous(g, try g.astype(t, .int32)) else try g.hostArray(std.mem.sliceAsBytes(&dummy_v), &.{8}, .int32);
    const pv = [8]i32{ @intCast(rows), @intCast(start), @intCast(c.index_topk), use_idx, scale_bits, @intCast(l_kv), 0, 0 };
    const pa = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
    var outs: [1]mlx.mlx_array = undefined;
    const cfg = trunk_kernels.sdpaIdxLaunch(rows, c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim, dt);
    try bd.apply(.glm_moe_dsa_sdpa_idx, &.{ ql_c, qp_c, kv_all, pe_all, idx, pa }, &cfg, &outs);
    return g.adopt(outs[0]);
}

/// Fast single-row absorbed attention (used by `mtp.zig`): uses bit-exact `exactNaxAbsorbedLatent` when `topk` is
/// present and `exact_attn_nax` is set, else `naxAbsorbedLatent` when `fused_attn` is set, else `absorbedRow`.
pub fn absorbedRowFast(g: *G, c: *const glm.Config, lw: *const Layer, q_nope: T, q_pe: T, kv: T, pe: T, topk: ?T, fused_attn: ?*const trunk_kernels.Bound, exact_attn_nax: ?*const trunk_kernels.Bound) !T {
    if (exact_attn_nax) |bd| if (topk != null and c.index_topk == 2048 and trunk_kernels.registersAttn(c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim) and g.dtypeOf(q_nope) == .bfloat16) {
        const q_lat = try g.reshape(try qlinear(g, q_nope, lw.embed_q), &.{ 1, @intCast(c.n_heads), @intCast(c.kv_lora_rank) });
        const idx_2d = try g.reshape(topk.?, &.{ 1, @intCast(c.index_topk) });
        const o_lat = try exactNaxAbsorbedLatent(g, c, bd, q_lat, q_pe, kv, pe, 1, idx_2d);
        return qlinear(g, try g.reshape(o_lat, &.{ 1, @intCast(c.n_heads), 1, @intCast(c.kv_lora_rank) }), lw.unembed_out);
    };
    if (fused_attn) |bd| if (trunk_kernels.registersAttn(c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim) and g.dtypeOf(q_nope) == .bfloat16) {
        const q_lat = try g.reshape(try qlinear(g, q_nope, lw.embed_q), &.{ 1, @intCast(c.n_heads), @intCast(c.kv_lora_rank) });
        const pos_len: u32 = @intCast(g.shapeOf(kv).dim(2));
        const idx_opt = if (topk) |t| try g.reshape(t, &.{ 1, @intCast(c.index_topk) }) else null;
        const o_lat = try naxAbsorbedLatent(g, c, bd, q_lat, q_pe, kv, pe, pos_len - 1, 1, idx_opt);
        return qlinear(g, try g.reshape(o_lat, &.{ 1, @intCast(c.n_heads), 1, @intCast(c.kv_lora_rank) }), lw.unembed_out);
    };
    return absorbedRow(g, c, lw, q_nope, q_pe, kv, pe, topk);
}

/// `absorbedRow` in the latent: the row's query already through embed_q (`q_lat`, `[1, heads, 1, kv_lora_rank]`), the
/// output before unembed_out (`[1, heads, 1, kv_lora_rank]`).
pub fn absorbedLatent(g: *G, c: *const glm.Config, q_lat: T, q_pe: T, kv: T, pe: T, topk: ?T) !T {
    const scale64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(c.qHeadDim())));
    var kv_sel = kv;
    var pe_sel = pe;
    if (topk) |t| {
        const kk: c_int = @intCast(c.index_topk);
        const idx = try g.reshape(t, &.{kk});
        kv_sel = try g.take(kv, idx, 2);
        pe_sel = try g.take(pe, idx, 2);
    }
    const scores = try g.matmul(try g.mul(q_pe, try g.scalar(scale64, g.dtypeOf(q_pe))), try swapLast(g, pe_sel));
    return sdpa(g, q_lat, kv_sel, kv_sel, @floatCast(scale64), scores);
}

/// How a forward of several rows attends: `.auto` (one row absorbed, several in the prompt form), or `.per_row` (each
/// row absorbed over the keys up to its own position, as serial steps run it: the draft lane's verify).
pub const Form = enum { auto, per_row };

/// Layer `l`'s attention over its input `x [rows, hidden]` (normed) at positions `[start, start + rows)`: the new KV
/// appended, the indexer's selection made (full layers) or read from `carry` (shared), the output `[rows, hidden]`.
/// `.per_row` takes a `Carry.perRow` (one block per row). A prompt (`.auto`) on the DSA kernels (`kernels`) runs
/// `selectSpans` and `attendSpans`.
pub fn attention(g: *G, c: *const glm.Config, lw: *const Layer, l: u32, x: T, start: u32, rows: u32, cache: *Cache, carry: *Carry, form: Form, kernels: bool, tk: ?*const topk_mod.Kernels) !T {
    return attentionWith(g, c, lw, l, x, start, rows, cache, carry, form, kernels, tk, null, null, null, null, false);
}

fn attentionWith(g: *G, c: *const glm.Config, lw: *const Layer, l: u32, x: T, start: u32, rows: u32, cache: *Cache, carry: *Carry, form: Form, kernels: bool, tk: ?*const topk_mod.Kernels, fused_attn: ?*const trunk_kernels.Bound, exact_attn_nax: ?*const trunk_kernels.Bound, re3d: ?*const rowexact.RowExact, res_h: ?T, deq_mla: bool) !T {
    const heads: c_int = @intCast(c.n_heads);
    const qhd: c_int = @intCast(c.qHeadDim());
    const n: c_int = @intCast(rows);
    var q: Query = undefined;
    var k: Keys = undefined;
    var wp_pre: ?T = null;
    const fused_in = if (row_exact) |re| (if (rows >= 2 and rows <= 16)
        try re.projectIn(g, x, lw.q_a, lw.kv_a, if (lw.indexer) |ix| ix.wk else null, if (lw.indexer) |ix| ix.weights_proj else null, c.kv_lora_rank, c.qk_rope_head_dim)
    else
        null) else null;
    if (fused_in) |fi| {
        const rd: u32 = c.qk_rope_head_dim;
        const rp: c_int = @intCast(rd);
        const kvr: c_int = @intCast(c.kv_lora_rank);
        const qr = try rmsNorm(g, fi.qa, lw.q_a_norm, glm.latent_norm_eps);
        const latent = try rmsNorm(g, fi.lat, lw.kv_a_norm, glm.latent_norm_eps);
        const k_pe = try rope(g, fi.pe, rd, c.rope_theta, start);
        k = .{ .latent = try g.reshape(latent, &.{ 1, n, kvr }), .k_pe = try g.reshape(k_pe, &.{ 1, n, rp }) };
        if (lw.indexer) |ix| {
            const ihd: c_int = @intCast(c.index_head_dim);
            const ik = try rope(g, try g.reshape(try layerNorm(g, fi.wk.?, ix.k_norm_w, ix.k_norm_b, glm.index_norm_eps), &.{ 1, 1, n, ihd }), rd, c.rope_theta, start);
            k.index = try g.reshape(ik, &.{ 1, n, ihd });
            wp_pre = fi.wp;
        }
        const fused_qb = try row_exact.?.projectQb(g, qr, lw.q_b, if (lw.indexer) |ix| ix.wq_b else null, c.n_heads, c.qk_nope_head_dim, c.qk_rope_head_dim, c.index_n_heads, c.index_head_dim);
        if (fused_qb) |fq| {
            q = .{
                .qr = qr,
                .q_nope = fq.q_nope_rm,
                .q_pe = try rope(g, fq.q_pe_hm, rd, c.rope_theta, start),
                .iq = if (fq.iq_hm) |iqr| try rope(g, iqr, rd, c.rope_theta, start) else null,
                .q_nope_rm = true,
            };
        } else {
            const nope: c_int = @intCast(c.qk_nope_head_dim);
            const qb = try g.transposeAxes(try g.reshape(try qlinear(g, qr, lw.q_b), &.{ 1, n, heads, qhd }), &.{ 0, 2, 1, 3 });
            q = .{ .qr = qr, .q_nope = try lastSlice(g, qb, 0, nope), .q_pe = try rope(g, try lastSlice(g, qb, nope, qhd), rd, c.rope_theta, start) };
            if (lw.indexer) |ix| q.iq = try rope(g, try g.transposeAxes(try g.reshape(try ixLinear(g, qr, ix.wq_b), &.{ 1, n, @intCast(c.index_n_heads), @intCast(c.index_head_dim) }), &.{ 0, 2, 1, 3 }), rd, c.rope_theta, start);
        }
    } else {
        q = try queryOf(g, c, lw, x, start, rows);
        k = try keysOf(g, c, lw, x, start, rows);
    }
    try cache.append(g, l, k.latent, k.k_pe, k.index);
    const kv_all = try cache.latentView(g, l);
    const pe_all = try cache.ropeView(g, l);
    // forwardRows' prompt: a verify passes `.per_row`.
    const prompt_form = form == .auto and rows > 1;
    if (pt.enabled and prompt_form) {
        var bufs: [4]T = undefined;
        _ = try pt.phase(g, cache.buffers(l, &bufs), .proj);
        _ = try pt.phase(g, &.{ q.q_nope, q.q_pe, q.qr }, .proj);
    }
    const spans = kernels and prompt_form;
    // The layer's spans in flight: its kind's window (the bill's).
    var win = SpanWindow.of(c.isFull(l), c.isSparse(l));
    if (lw.indexer) |ix| {
        const ik_all = try cache.indexView(g, l);
        // A serial decode step reads the f32 keys the cache keeps (the fused decode route).
        if (spans) {
            try selectSpans(g, c, ix, x, q.iq.?, ik_all, start, carry, &win, tk);
        } else if (!prompt_form and tk != null and tk.?.idx_score and rows >= 1 and rows <= 8) {
            try selectNaxRows(g, c, ix, x, q.iq.?, ik_all, start, rows, carry, tk.?);
        } else if (row_exact != null and form == .per_row and rows > 1) {
            try selectVerifyExact(g, c, ix, x, wp_pre, q.iq.?, ik_all, if (cache.keep_f32 and start + rows > c.index_topk) try cache.indexF32View(g, l) else null, start, rows, carry, tk);
        } else try select(g, c, ix, x, q.iq.?, ik_all, if (cache.keep_f32 and rows == 1 and start + rows > c.index_topk) try cache.indexF32View(g, l) else null, start, rows, carry, tk);
    }
    if (pt.enabled and prompt_form) {
        var sel: std.ArrayList(T) = .empty;
        defer sel.deinit(carry.a);
        for (carry.topk) |t| if (t) |x_| try sel.append(carry.a, x_);
        _ = try pt.phase(g, sel.items, .index);
    }
    const can_exact_nax_attn = !spans and !prompt_form and exact_attn_nax != null and rows >= 1 and rows <= 8 and c.index_topk == 2048 and trunk_kernels.registersAttn(c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim) and g.dtypeOf(q.q_nope) == .bfloat16;
    if (can_exact_nax_attn) {
        var all_topk = true;
        for (carry.topk[0..rows]) |t| {
            if (t == null) {
                all_topk = false;
                break;
            }
        }
        if (all_topk) {
            const q_lat = if (re3d) |r3|
                try r3.project3d(g, q.q_nope, lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, rows, c.n_heads, c.qk_nope_head_dim, c.kv_lora_rank, q.q_nope_rm, true)
            else
                null;
            const ql = q_lat orelse blk: {
                const qin = if (q.q_nope_rm) try g.reshape(q.q_nope, &.{ n, heads, 1, @intCast(c.qk_nope_head_dim) }) else try g.transposeAxes(q.q_nope, &.{ 2, 1, 0, 3 });
                const tmp = try qlinear(g, qin, lw.embed_q);
                break :blk try g.reshape(tmp, &.{ n, heads, @intCast(c.kv_lora_rank) });
            };
            const idx_2d: T = carry.topk_batch orelse blk: {
                if (rows == 1) break :blk try g.reshape(carry.topk[0].?, &.{ 1, @intCast(c.index_topk) });
                var ids_arr: [8]T = undefined;
                for (0..rows) |i| ids_arr[i] = try g.reshape(carry.topk[i].?, &.{ 1, @intCast(c.index_topk) });
                const cat = try g.concat(ids_arr[0..rows], 0);
                carry.setBatch(g, cat);
                break :blk cat;
            };
            const o_lat = try exactNaxAbsorbedLatent(g, c, exact_attn_nax.?, ql, q.q_pe, kv_all, pe_all, rows, idx_2d);
            const o_rm = if (re3d) |r3|
                try r3.project3d(g, o_lat, lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, rows, c.n_heads, c.kv_lora_rank, c.v_head_dim, true, true)
            else
                null;
            const o2 = if (o_rm) |orm|
                try g.reshape(orm, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) })
            else blk: {
                const tmp = try qlinear(g, try g.reshape(o_lat, &.{ n, heads, 1, @intCast(c.kv_lora_rank) }), lw.unembed_out);
                break :blk try g.reshape(tmp, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) });
            };
            return qlinearAdd(g, o2, res_h, lw.o);
        }
    }
    const can_nax_attn = !spans and !prompt_form and fused_attn != null and rows >= 1 and rows <= 8 and trunk_kernels.registersAttn(c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim) and g.dtypeOf(q.q_nope) == .bfloat16;
    if (can_nax_attn) {
        var all_topk = true;
        var none_topk = true;
        for (carry.topk[0..rows]) |t| {
            if (t == null) all_topk = false else none_topk = false;
        }
        if (all_topk or none_topk) {
            const q_lat = if (re3d) |r3|
                try r3.project3d(g, q.q_nope, lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, rows, c.n_heads, c.qk_nope_head_dim, c.kv_lora_rank, q.q_nope_rm, true)
            else
                null;
            const ql = q_lat orelse blk: {
                const qin = if (q.q_nope_rm) try g.reshape(q.q_nope, &.{ n, heads, 1, @intCast(c.qk_nope_head_dim) }) else try g.transposeAxes(q.q_nope, &.{ 2, 1, 0, 3 });
                const tmp = try qlinear(g, qin, lw.embed_q);
                break :blk try g.reshape(tmp, &.{ n, heads, @intCast(c.kv_lora_rank) });
            };
            const idx_opt: ?T = if (all_topk) blk: {
                if (rows == 1) break :blk try g.reshape(carry.topk[0].?, &.{ 1, @intCast(c.index_topk) });
                var ids_arr: [8]T = undefined;
                for (0..rows) |i| ids_arr[i] = try g.reshape(carry.topk[i].?, &.{ 1, @intCast(c.index_topk) });
                break :blk try g.concat(ids_arr[0..rows], 0);
            } else null;
            const o_lat = try naxAbsorbedLatent(g, c, fused_attn.?, ql, q.q_pe, kv_all, pe_all, start, rows, idx_opt);
            const o_rm = if (re3d) |r3|
                try r3.project3d(g, o_lat, lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, rows, c.n_heads, c.kv_lora_rank, c.v_head_dim, true, true)
            else
                null;
            const o2 = if (o_rm) |orm|
                try g.reshape(orm, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) })
            else blk: {
                const tmp = try qlinear(g, try g.reshape(o_lat, &.{ n, heads, 1, @intCast(c.kv_lora_rank) }), lw.unembed_out);
                break :blk try g.reshape(tmp, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) });
            };
            return qlinearAdd(g, o2, res_h, lw.o);
        }
    }
    var out: T = undefined;
    if (spans) {
        out = try attendSpans(g, c, lw, q.q_nope, q.q_pe, kv_all, pe_all, start, @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(qhd)))), carry, &win, deq_mla);
    } else if (rows == 1) {
        if (re3d) |r3| {
            const ql_opt = try r3.project3d(g, q.q_nope, lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, 1, c.n_heads, c.qk_nope_head_dim, c.kv_lora_rank, q.q_nope_rm, true);
            if (ql_opt) |ql_rm| {
                const o_lat = try absorbedLatent(g, c, try g.reshape(ql_rm, &.{ 1, heads, 1, @intCast(c.kv_lora_rank) }), q.q_pe, kv_all, pe_all, carry.topk[0]);
                const uo_opt = try r3.project3d(g, try g.reshape(o_lat, &.{ 1, heads, @intCast(c.kv_lora_rank) }), lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, 1, c.n_heads, c.kv_lora_rank, c.v_head_dim, true, true);
                if (uo_opt) |orm| {
                    return qlinearAdd(g, try g.reshape(orm, &.{ 1, heads * @as(c_int, @intCast(c.v_head_dim)) }), res_h, lw.o);
                }
                out = try qlinear(g, o_lat, lw.unembed_out);
            } else {
                out = try absorbedRow(g, c, lw, q.q_nope, q.q_pe, kv_all, pe_all, carry.topk[0]);
            }
        } else {
            out = try absorbedRow(g, c, lw, q.q_nope, q.q_pe, kv_all, pe_all, carry.topk[0]);
        }
    } else if (form == .per_row) {
        // `absorbedRow` per row, the rows through embed_q and unembed_out in one launch each (via vqmv3d when available,
        // reading each head's weights ONCE across all R rows with zero transpose copies).
        const kvr: c_int = @intCast(c.kv_lora_rank);
        const ql_3d = if (re3d) |r3|
            try r3.project3d(g, q.q_nope, lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, rows, c.n_heads, c.qk_nope_head_dim, c.kv_lora_rank, q.q_nope_rm, true)
        else
            null;
        const q_lat = if (ql_3d) |ql_rm|
            try g.reshape(ql_rm, &.{ n, heads, 1, kvr })
        else blk: {
            const qin = if (q.q_nope_rm) try g.reshape(q.q_nope, &.{ n, heads, 1, @intCast(c.qk_nope_head_dim) }) else try g.transposeAxes(q.q_nope, &.{ 2, 1, 0, 3 });
            break :blk try qlinear(g, qin, lw.embed_q);
        };
        var outs: std.ArrayList(T) = .empty;
        defer outs.deinit(carry.a);
        var all_topk = true;
        for (carry.topk[0..rows]) |t| {
            if (t == null) {
                all_topk = false;
                break;
            }
        }
        if (all_topk and rows <= 8) {
            const kk: c_int = @intCast(c.index_topk);
            var id_parts: [8]T = undefined;
            for (0..rows) |i| id_parts[i] = try g.reshape(carry.topk[i].?, &.{kk});
            const flat_idx = try g.concat(id_parts[0..rows], 0);
            const kv_batched = try g.take(kv_all, flat_idx, 2);
            const pe_batched = try g.take(pe_all, flat_idx, 2);
            for (0..rows) |i| {
                const r: c_int = @intCast(i);
                const lo: c_int = r * kk;
                const hi: c_int = lo + kk;
                const ql = try g.slice(q_lat, &.{ r, 0, 0, 0 }, &.{ r + 1, heads, 1, kvr }, &.{ 1, 1, 1, 1 });
                try outs.append(carry.a, try absorbedLatent(g, c, ql, try rowSlice(g, q.q_pe, r, r + 1), try rowSlice(g, kv_batched, lo, hi), try rowSlice(g, pe_batched, lo, hi), null));
            }
        } else {
            for (0..rows) |i| {
                const r: c_int = @intCast(i);
                const nk: c_int = @intCast(start + i + 1);
                const ql = try g.slice(q_lat, &.{ r, 0, 0, 0 }, &.{ r + 1, heads, 1, kvr }, &.{ 1, 1, 1, 1 });
                try outs.append(carry.a, try absorbedLatent(g, c, ql, try rowSlice(g, q.q_pe, r, r + 1), try rowSlice(g, kv_all, 0, nk), try rowSlice(g, pe_all, 0, nk), carry.topk[i]));
            }
        }
        const o_cat = try g.concat(outs.items, 0);
        if (re3d) |r3| {
            if (try r3.project3d(g, try g.reshape(o_cat, &.{ n, heads, kvr }), lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, rows, c.n_heads, c.kv_lora_rank, c.v_head_dim, true, true)) |orm| {
                return qlinearAdd(g, try g.reshape(orm, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) }), res_h, lw.o);
            }
        }
        out = try g.transposeAxes(try qlinear(g, o_cat, lw.unembed_out), &.{ 2, 1, 0, 3 });
    } else {
        // The prompt form: the latent expanded per head (k through embed_q, v through unembed_out), in query blocks.
        const scale64: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(qhd)));
        const scale: f32 = @floatCast(scale64);
        const qs = try g.scalar(scale64, g.dtypeOf(q.q_pe));
        const k_all = try qlinearT(g, kv_all, lw.embed_q);
        const v_all = try qlinear(g, kv_all, lw.unembed_out);
        var outs: std.ArrayList(T) = .empty;
        defer outs.deinit(carry.a);
        errdefer for (outs.items) |o| g.release(o);
        for (0..carry.nBlocks()) |i| {
            const b0 = carry.bounds[i];
            const b1 = carry.bounds[i + 1];
            const nb = start + b1;
            const m = g.mark();
            const qn = try rowSlice(g, q.q_nope, @intCast(b0), @intCast(b1));
            const qp = try rowSlice(g, q.q_pe, @intCast(b0), @intCast(b1));
            var pe = try g.matmul(try g.mul(qp, qs), try swapLast(g, try rowSlice(g, pe_all, 0, @intCast(nb))));
            var mask = try causalMask(g, start + b0, b1 - b0, nb);
            if (carry.topk[i]) |t| {
                const sm = try putAlongAxis(g, try g.zeros(&.{ 1, 1, @intCast(b1 - b0), @intCast(nb) }, .bool_), t, try g.scalar(1, .bool_), -1);
                mask = try g.logicalAnd(sm, mask);
            }
            pe = try g.where(mask, pe, try g.scalar(bf16_min, g.dtypeOf(pe)));
            const o = try sdpa(g, qn, try rowSlice(g, k_all, 0, @intCast(nb)), try rowSlice(g, v_all, 0, @intCast(nb)), scale, pe);
            try outs.append(carry.a, g.keep(o));
            g.resetTo(m);
        }
        if (outs.items.len == 1) {
            out = try g.adopt(outs.items[0]);
        } else {
            out = try g.concat(outs.items, 2);
            for (outs.items) |o| g.release(o);
        }
        outs.clearRetainingCapacity();
    }
    if (pt.enabled and prompt_form) pt.chargeAttn(lw.indexer != null, try pt.phase(g, &.{out}, .attn));
    const o2 = try g.reshape(try g.transposeAxes(out, &.{ 0, 2, 1, 3 }), &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) });
    return qlinearAdd(g, o2, res_h, lw.o);
}

/// `down(silu(gate(x)) * up(x))` (the dense MLP and the shared expert).
pub fn mlp(g: *G, m: Mlp, x: T) !T {
    return qlinear(g, try g.mul(try g.silu(try qlinear(g, x, m.gate)), try qlinear(g, x, m.up)), m.down);
}

pub fn mlpAdd(g: *G, m: Mlp, x: T, res: T) !T {
    return qlinearAdd(g, try g.mul(try g.silu(try qlinear(g, x, m.gate)), try qlinear(g, x, m.up)), res, m.down);
}

/// One routed layer's routing: the top-k expert ids `[n, k]` (int32) and their weights `[n, k]` (f32).
pub const Routing = struct { indices: T, weights: T };

/// `group_expert_select` at n_group 1: fp32 logits `x @ w.T`, sigmoid, the correction bias for the choice, the
/// top-k by argpartition, the sigmoid scores of the chosen normalized (`norm_topk_prob`) and scaled.
pub fn route(g: *G, c: *const glm.Config, r: Router, x: T) !Routing {
    const k: c_int = @intCast(c.n_experts_per_tok);
    const logits = try g.matmul(try g.astype(x, .float32), try g.transpose(try g.astype(r.w, .float32)));
    const sig = try g.sigmoid(logits);
    const sc = try g.add(sig, r.bias);
    const inds = try lastSlice(g, try g.argpartition(try g.neg(sc), k - 1, -1), 0, k);
    var w = try g.takeAlongAxis(sig, inds, -1);
    if (c.norm_topk_prob) w = try g.div(w, try g.sum(w, -1, true));
    w = try g.mul(w, try g.scalar(c.routed_scaling_factor, .float32));
    return .{ .indices = try g.astype(inds, .int32), .weights = w };
}

/// `route`, on the fused router's kernels where `rk` is set and takes `x` (1..8 rows: `rt_gemv`/`rt_gemv_mr` +
/// `rt_pick`; >8 prompt rows up to 65535: exact f32 matmul + `rt_pick`, eliminating 9 ops & ~84 MB/layer).
pub fn routeRow(g: *G, c: *const glm.Config, r: Router, x: T, rk: ?*const router_mod.Kernels) !Routing {
    if (rk) |k| {
        if (k.takesRows(g, r.w, r.bias, x)) {
            const o = try k.route(g, r.w, r.bias, x);
            if (router_mod.engaged == 0) sdk.log.info("glm_moe_dsa: fused router: the first row routed on its kernels\n", .{});
            router_mod.engaged +%= @intCast(g.shapeOf(x).dim(0));
            return .{ .indices = o.indices, .weights = o.weights };
        }
        const xs = g.shapeOf(x);
        if (xs.n == 2 and xs.dim(0) > 16 and xs.dim(0) <= 65535 and xs.dim(1) == k.hidden) {
            const logits = try g.matmul(try g.astype(x, .float32), try g.transpose(try g.astype(r.w, .float32)));
            if (k.takesPick(g, r.bias, logits)) {
                const o = try k.pickRows(g, logits, r.bias);
                return .{ .indices = o.indices, .weights = o.weights };
            }
        }
        if (router_mod.declined == 0) {
            const why = std.fmt.bufPrint(&router_mod.why, "x {t} {d} values, weight {t} {d}, bias {t} {d}", .{ g.dtypeOf(x), g.shapeOf(x).numel(), g.dtypeOf(r.w), g.shapeOf(r.w).numel(), g.dtypeOf(r.bias), g.shapeOf(r.bias).numel() }) catch "";
            router_mod.why_len = why.len;
            sdk.log.info("glm_moe_dsa: fused router declined a row ({s}): the op chain routes it\n", .{why});
        }
        router_mod.declined +%= 1;
    }
    return route(g, c, r, x);
}

/// The routing criterion of router `r` on `x` (sigmoid + bias, f32 `[n, n_experts]`): the lookahead's predictor of the
/// next routed layer.
pub fn routerScores(g: *G, r: Router, x: T) !T {
    const logits = try g.matmul(try g.astype(x, .float32), try g.transpose(try g.astype(r.w, .float32)));
    return g.astype(try g.add(try g.sigmoid(logits), r.bias), .float32);
}

/// The quantized embedding of `ids` (`nn.QuantizedEmbedding`): the rows' codes, scales and biases dequantized.
pub fn embed(g: *G, w: *const Weights, ids: []const u32) !T {
    const idx = try g.hostArray(std.mem.sliceAsBytes(ids), &.{@intCast(ids.len)}, .uint32);
    const e = w.embed;
    return g.dequantizeWith(try g.take(e.w, idx, 0), try g.take(e.s, idx, 0), try g.take(e.b, idx, 0), e.bits, glm.group_size, .affine);
}

/// The last row's logits `[1, vocab]`: the final norm and the quantized head.
pub fn head(g: *G, c: *const glm.Config, w: *const Weights, h: T) !T {
    const rows = g.shapeOf(h).dim(0);
    const last = try g.slice(h, &.{ rows - 1, 0 }, &.{ rows, @intCast(c.hidden_size) }, &.{ 1, 1 });
    return qlinear(g, try rmsNorm(g, last, w.norm, c.rms_norm_eps), w.lm_head);
}

/// The experts read ahead for routed layer `lw` (the read-ahead predictor): the router on the layer's input before its
/// attention (the post-attention norm of the residual), each row's top-k counted, hottest first (ties by id:
/// `rankHottest`, DeepSeek-V4.1's seed ranking).
pub fn predictSeed(g: *G, a: std.mem.Allocator, c: *const glm.Config, lw: *const Layer, h: T, rows: u32, out: *std.ArrayList(u16)) !void {
    const xp = try rmsNorm(g, h, lw.post_norm, c.rms_norm_eps);
    const rt = try route(g, c, lw.router.?, xp);
    const ids = try a.alloc(u16, rows * c.n_experts_per_tok);
    defer a.free(ids);
    _ = try g.hostIds(rt.indices, ids);
    const counts = try a.alloc(u32, c.n_routed_experts);
    defer a.free(counts);
    @memset(counts, 0);
    for (ids) |e| counts[e] += 1;
    try out.resize(a, counts.len);
    out.shrinkRetainingCapacity(expert_policy.rankHottest(counts, out.items).len);
}

/// A prompt's attention runs on the DSA kernels (`Routes.dsa`): the model's dims fit them, the stream is a GPU's and
/// both kernels build and run there (a GPU without the tensor units refuses the build).
pub fn dsaKernelsRun(gpa: std.mem.Allocator, s: mlx.mlx_stream, c: *const glm.Config) !bool {
    if (!glm.dsaKernelsFit(c) or !mlx.streamIsGpu(s)) return false;
    var g = try G.init(gpa, s);
    defer g.deinit();
    const had_error = mlx.errorPending();
    runDsaProbe(&g, c) catch |e| {
        var buf: [512]u8 = undefined;
        const msg = if (had_error) null else mlx.takeError(&buf);
        sdk.log.info("glm_moe_dsa: the DSA kernels do not run on this device ({s}: {s}): the prompt's attention runs in the reference's form\n", .{ @errorName(e), msg orelse "" });
        return false;
    };
    return true;
}

fn runDsaProbe(g: *G, c: *const glm.Config) !void {
    const h: c_int = @intCast(c.n_heads);
    const ih: c_int = @intCast(c.index_n_heads);
    const q = try g.zeros(&.{ 1, h, 1, @intCast(c.kv_lora_rank) }, .bfloat16);
    const qp = try g.zeros(&.{ 1, h, 1, @intCast(c.qk_rope_head_dim) }, .bfloat16);
    const lat = try g.zeros(&.{ 1, 1, 1, @intCast(c.kv_lora_rank) }, .bfloat16);
    const pe = try g.zeros(&.{ 1, 1, 1, @intCast(c.qk_rope_head_dim) }, .bfloat16);
    const idx = try g.zeros(&.{ 1, 1, 1 }, .int32);
    const o = try g.adopt((try dsa.sparseLatentRope(g.s, q, qp, lat, pe, idx, 1)) orelse return error.DsaKernelDeclined);
    const iq = try g.zeros(&.{ 1, 1, ih, @intCast(c.index_head_dim) }, .bfloat16);
    const w = try g.zeros(&.{ 1, 1, ih }, .float32);
    const ik = try g.zeros(&.{ 1, 1, @intCast(c.index_head_dim) }, .bfloat16);
    const s = try g.adopt((try dsa.indexerScores(g.s, iq, w, ik, 0, 1)) orelse return error.DsaKernelDeclined);
    try g.evalAll(&.{ o, s });
}

/// The forward's construction-time routes.
pub const Routes = struct {
    /// P1: each routed layer of a wide prompt call reads its predicted experts ahead during its attention.
    read_ahead: bool = false,
    /// Decode calls hand the driver the next routed layer's scores (the stream's lookahead).
    lookahead: bool = false,
    /// The widest call the driver's decode lane takes (the stream's `max_route_ids`).
    max_route_ids: u32 = 48,
    /// A prompt's attention on the DSA kernels (the module's probe passed on this device).
    dsa: bool = false,
    /// The indexer's top-k on the GPU kernels (`glm_moe_dsa_topk.Kernels`, built and run once at construction where the
    /// stream is the GPU's and the model's top-k is one the kernel serves); null: argpartition.
    topk: ?*const topk_mod.Kernels = null,
    /// One row's router on the fused router's kernels (`router.zig`, `fused_router`); null: the op chain (`route`).
    router: ?*const router_mod.Kernels = null,
    /// The wave probe, a diagnostic the module arms (`WaveProbe`); null: off.
    wave_probe: ?*WaveProbe = null,
    /// The draft lane's verify row-exact (`rowexact.zig`; the module's whenever the lane drafts); null: the verify's
    /// rows through MLX's multi-row products (exact on MLX's CPU only).
    row_exact: ?*const rowexact.RowExact = null,
    /// 3D batched multi-head projection (`vqmv3d`, bit-exact to MLX 1-row `quantizedMatmul`) for `embed_q`/`unembed_out`.
    vqmv3d: ?*const rowexact.RowExact = null,
    /// Zero-copy scalar FP32 sparse MLA decode (`fused_attn`, opt-in).
    fused_attn: ?*const trunk_kernels.Bound = null,
    /// Bit-exact zero-copy Metal 4 NAX sparse MLA decode (`attn_qk_nax` + `attn_pv_nax`, 0 diffs vs MLX fallback).
    exact_attn_nax: ?*const trunk_kernels.Bound = null,
    /// Fused decode/verify layers built before one `asyncEval` (layer 0 always committed early; 1 = every layer).
    commit_stride: u32 = 1,
    /// MLX command-buffer limits while a decode/verify step encodes (`0` = MLX default).
    buffer_ops: i32 = 0,
    buffer_mb: i32 = 0,
    /// Zero-sync GPU-resident NAX MoE prefill when all experts of a layer are base-resident.
    resident_prefill: bool = true,
    /// Dequantize batched 3D `embed_q` / `unembed_out` once per layer during prompt spans (`rows >= 1024`).
    prefill_deq_mla: bool = true,
};

extern "c" fn dsv41_command_buffer_limits(ops_: c_int, mb: c_int, prev_ops: *c_int, prev_mb: *c_int) c_int;

pub const BufferLimits = struct {
    prev: ?[2]c_int = null,

    pub fn set(rt: Routes) BufferLimits {
        if (rt.buffer_ops <= 0 and rt.buffer_mb <= 0) return .{};
        var p: [2]c_int = .{ 0, 0 };
        if (dsv41_command_buffer_limits(rt.buffer_ops, rt.buffer_mb, &p[0], &p[1]) != 0) return .{};
        return .{ .prev = p };
    }

    pub fn restore(bl: BufferLimits) void {
        const p = bl.prev orelse return;
        var q: [2]c_int = undefined;
        _ = dsv41_command_buffer_limits(p[0], p[1], &q[0], &q[1]);
    }
};

/// A diagnostic the module arms at construction (`GLM53_WAVE_PROBE`, off by default): each prompt layer's MLX peak above
/// MLX's active bytes at the layer's start, by stage (the attention through the residual, the router and the routed call,
/// the tail through the layer's eval), and MLX's cache at the layer's end. Each stage ends with an eval of what it built
/// and restarts MLX's peak; the pass's highest peak is kept here (`peak`) for the prompt's phase record. Only with the
/// probe on do the stage evals run.
pub const WaveProbe = struct {
    pub const Stage = enum { attn, moe, tail };
    /// One layer: MLX's active bytes, MLX's cache and the footprint at its start; per stage MLX's peak as a rise over
    /// the start and the footprint's high-water over the stage; MLX's cache at the tail's end.
    pub const Probed = struct { start: u64 = 0, attn: u64 = 0, moe: u64 = 0, tail: u64 = 0, cache: u64 = 0, cache_start: u64 = 0, footprint: u64 = 0, fp: [3]u64 = @splat(0) };
    layers: [glm.max_layers]Probed = @splat(.{}),
    n: u32 = 0,
    rows: u32 = 0,
    positions: u32 = 0,
    /// The pass's high-water marks so far: MLX's peak and the footprint's (each restarts at every mark).
    peak: u64 = 0,
    footprint_peak: u64 = 0,

    const Counters = struct { active: u64, peak: u64, cache: u64, footprint: u64, footprint_peak: u64 };

    fn counters() Counters {
        var active: usize = 0;
        var peak: usize = 0;
        var cache: usize = 0;
        _ = mlx.mlx_get_active_memory(&active);
        _ = mlx.mlx_get_peak_memory(&peak);
        _ = mlx.mlx_get_cache_memory(&cache);
        const pm = sdk.memory.processMemory();
        return .{ .active = active, .peak = @max(peak, active), .cache = cache, .footprint = pm.footprint, .footprint_peak = @max(pm.footprint_interval_peak, pm.footprint) };
    }

    /// The marks so far into the pass's, both restarted.
    fn restart(p: *WaveProbe, c: Counters) void {
        p.peak = @max(p.peak, c.peak);
        p.footprint_peak = @max(p.footprint_peak, c.footprint_peak);
        _ = mlx.mlx_reset_peak_memory();
        sdk.memory.startFootprintInterval();
    }

    /// A prompt call of `rows` rows ending at `positions`: the probe's layers start over.
    pub fn call(p: *WaveProbe, rows: u32, positions: u32) void {
        p.n = 0;
        p.rows = rows;
        p.positions = positions;
    }

    fn begin(p: *WaveProbe, l: u32) void {
        const c = counters();
        p.restart(c);
        p.layers[l] = .{ .start = c.active, .cache_start = c.cache, .footprint = c.footprint };
        p.n = @max(p.n, l + 1);
    }

    fn mark(p: *WaveProbe, l: u32, s: Stage) void {
        const c = counters();
        p.restart(c);
        const x = &p.layers[l];
        const rise = c.peak -| x.start;
        x.fp[@intFromEnum(s)] = c.footprint_peak;
        switch (s) {
            .attn => x.attn = rise,
            .moe => x.moe = rise,
            .tail => {
                x.tail = rise;
                x.cache = c.cache;
            },
        }
    }

    /// The pass's high-water marks: MLX's peak and the footprint's.
    pub const Peaks = struct { mlx: u64, footprint: u64 };

    /// The pass's high-water marks, the current stage's included.
    pub fn passPeaks(p: *const WaveProbe) Peaks {
        const c = counters();
        return .{ .mlx = @max(p.peak, c.peak), .footprint = @max(p.footprint_peak, c.footprint_peak) };
    }

    /// One JSON line's payload: the call's rows and positions and each layer's readings (bytes): MLX's start, its rises
    /// at the attention, the routed call and the tail, its cache at the tail's end and at the start, the footprint at
    /// the start and its high-water over each stage.
    pub fn format(p: WaveProbe, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.print("{{\"rows\":{d},\"positions\":{d},\"peak\":{d},\"footprint_peak\":{d},\"layers\":[", .{ p.rows, p.positions, p.peak, p.footprint_peak });
        for (p.layers[0..p.n], 0..) |x, l| try w.print("{s}[{d},{d},{d},{d},{d},{d},{d},{d},{d},{d}]", .{ if (l == 0) "" else ",", x.start, x.attn, x.moe, x.tail, x.cache, x.cache_start, x.footprint, x.fp[0], x.fp[1], x.fp[2] });
        try w.writeAll("]}");
    }
};

/// Maximum number of trunk layers whose post-layer residual hidden state can be captured in one forward (DFlash2).
pub const max_captures: usize = 8;

/// What a forward returns beyond the last row's logits.
pub const Want = struct {
    /// The draft lane's verify: every row's logits, the attention per row (`Form.per_row`), and the decode lane's
    /// routes (no per-layer evaluation, the lookahead's scores).
    verify: bool = false,
    /// Every row's final-normed hidden `[rows, hidden]` kept (the MTP layer's input).
    hidden: bool = false,
    /// Sorted ascending 0-indexed trunk layer indices whose post-layer residual `next_h` to keep (DFlash2).
    capture_layers: []const u32 = &.{},
    /// First row of `next_h` to keep in each capture (used in long prompts so only the last `<= window - 1` rows stay).
    capture_from_row: u32 = 0,
};

/// A forward's kept results: the logits (`[1, vocab]`, or `[rows, vocab]` under `Want.verify`), the final-normed
/// hidden under `Want.hidden`, and any layer captures under `Want.capture_layers`; the caller frees all kept handles.
pub const Out = struct {
    logits: T,
    hidden: ?T = null,
    captures: [max_captures]?T = @splat(null),
    n_captures: usize = 0,
};

/// One forward of `ids` at positions `[start, start + ids.len)` through every layer (each layer's KV appended to
/// `cache`), the routed experts through `ex` (`call`, `readAheadSeed`): the last row's logits `[1, vocab]`, a kept
/// handle the caller frees. A prompt forward commits each layer's results once built and goes on without waiting (the
/// next routed layer's routing barrier is the host's one wait on the GPU).
pub fn forward(g: *G, a: std.mem.Allocator, c: *const glm.Config, w: *const Weights, ids: []const u32, start: u32, cache: *Cache, ex: anytype, rt: Routes) !T {
    return (try forwardRows(g, a, c, w, ids, start, cache, ex, rt, .{})).logits;
}

/// The experts driver's type behind `forwardRows`' `ex` (a pointer to it, or the driver itself).
fn ExOf(comptime P: type) type {
    return if (@typeInfo(P) == .pointer) @typeInfo(P).pointer.child else P;
}

/// `forward` with `want`'s results.
pub fn forwardRows(g: *G, a: std.mem.Allocator, c: *const glm.Config, w: *const Weights, ids: []const u32, start: u32, cache: *Cache, ex: anytype, rt: Routes, want: Want) !Out {
    const rows: u32 = @intCast(ids.len);
    const prompt = rows > 1 and !want.verify;
    // A row-exact verify of several rows (one row is the serial step's forward already).
    const exact = want.verify and rows > 1 and rt.row_exact != null;
    if (exact) row_exact = rt.row_exact;
    defer row_exact = null;
    var carry = if (want.verify) try Carry.perRow(a, rows) else try Carry.init(a, c, rows, start + rows, rt.dsa);
    defer carry.deinit(g);
    var seed: std.ArrayList(u16) = .empty;
    defer seed.deinit(a);
    const m0 = g.mark();
    defer g.resetTo(m0);
    var h = g.keep(try embed(g, w, ids));
    defer g.release(h);
    const wide = rows * c.n_experts_per_tok > rt.max_route_ids;
    const probe: ?*WaveProbe = if (prompt) rt.wave_probe else null;
    if (probe) |p| p.call(rows, start + rows);
    const bl = if (!prompt) BufferLimits.set(rt) else BufferLimits{};
    defer bl.restore();
    var since_commit: u32 = 0;
    const stride: u32 = @max(rt.commit_stride, 1);
    var captures: [max_captures]?T = @splat(null);
    var cap_i: usize = 0;
    errdefer for (captures[0..cap_i]) |cap_opt| if (cap_opt) |cap_x| g.release(cap_x);
    std.debug.assert(want.capture_layers.len <= max_captures and want.capture_from_row <= rows);
    for (w.layers, 0..) |*lw, li| {
        const l: u32 = @intCast(li);
        const m = g.mark();
        if (probe) |p| p.begin(l);
        if (pt.enabled and prompt) pt.start();
        const all_res = if (comptime @hasDecl(ExOf(@TypeOf(ex)), "allResident"))
            (lw.bank_layer != null and ex.allResident(lw.bank_layer.?))
        else
            false;
        // P1: every prompt-phase call's predictor (the read-ahead takes the layer's empty rows, then the rows of the
        // residents the prediction leaves out); skipped when all experts are already resident in `.base`.
        if (rt.read_ahead and prompt and lw.bank_layer != null and !all_res and ex.prompting()) {
            try predictSeed(g, a, c, lw, h, rows, &seed);
            try ex.readAheadSeed(lw.bank_layer.?, seed.items);
        }
        // A wide prompt call's misses read before its attention (`Experts.stageMisses`): skipped when all experts are resident.
        if (prompt and wide and lw.bank_layer != null and !all_res and rows * c.n_experts_per_tok >= 8 * c.n_routed_experts) try ex.stageMisses(lw.bank_layer.?);
        errdefer ex.dropStaged();
        if (pt.enabled and prompt) _ = try pt.phase(g, &.{}, .seed);
        const x = try rmsNorm(g, h, lw.input_norm, c.rms_norm_eps);
        const h1 = try attentionWith(g, c, lw, l, x, start, rows, cache, &carry, if (want.verify) .per_row else .auto, rt.dsa, rt.topk, if (prompt) null else rt.fused_attn, if (prompt) null else rt.exact_attn_nax, if (prompt) null else rt.vqmv3d, h, if (prompt) rt.prefill_deq_mla else false);
        if (pt.enabled and prompt) _ = try pt.phase(g, &.{h1}, .oproj);
        if (probe) |p| {
            try g.evalAll(&.{h1});
            p.mark(l, .attn);
        }
        defer if (probe) |p| p.mark(l, .tail);
        const x2 = try rmsNorm(g, h1, lw.post_norm, c.rms_norm_eps);
        var on_fused = false;
        var added_h1 = false;
        const f = if (lw.dense) |d| blk: {
            added_h1 = true;
            break :blk try mlpAdd(g, d, x2, h1);
        } else blk: {
            if (exact) {
                const mr = try moeRows(g, c, lw, x2, rows, ex, rt, h1);
                added_h1 = mr.added_res;
                break :blk mr.y;
            }
            const r = try routeRow(g, c, lw.router.?, x2, rt.router);
            if (pt.enabled and prompt) _ = try pt.phase(g, &.{ x2, r.indices, r.weights }, .router);
            // Zero-sync GPU-resident NAX prompt MoE + fused shared + residual add (all experts resident in `.base`).
            if (comptime @hasDecl(ExOf(@TypeOf(ex)), "callResidentWideRes")) {
                if (rt.resident_prefill and prompt and all_res) {
                    const shared_p = try mlp(g, lw.shared.?, x2);
                    if (pt.enabled) _ = try pt.phase(g, &.{shared_p}, .mlp);
                    if (try ex.callResidentWideRes(g, lw.bank_layer.?, x2, r.indices, r.weights, shared_p, h1)) |y| {
                        if (pt.enabled) _ = try pt.phase(g, &.{y}, .routed);
                        if (probe) |p| {
                            try g.evalAll(&.{y});
                            p.mark(l, .moe);
                        }
                        added_h1 = true;
                        break :blk y;
                    }
                }
            }
            // One decode row on a layer that holds every expert: the resident fused route, the same bits with no barrier.
            if (comptime @hasDecl(ExOf(@TypeOf(ex)), "fusedRowRes")) {
                if (rows == 1) if (try ex.fusedRowRes(g, lw.bank_layer.?, x2, r.indices, r.weights, lw.shared.?, h1)) |y| {
                    on_fused = true;
                    added_h1 = true;
                    break :blk y;
                };
            } else if (comptime @hasDecl(ExOf(@TypeOf(ex)), "fusedRow")) {
                if (rows == 1) if (try ex.fusedRow(g, lw.bank_layer.?, x2, r.indices, r.weights, lw.shared.?)) |y| {
                    on_fused = true;
                    break :blk y;
                };
            }
            const next: ?T = if (rt.lookahead and !prompt and li + 1 < w.layers.len and w.layers[li + 1].router != null) try routerScores(g, w.layers[li + 1].router.?, x2) else null;
            // A decode-lane call takes the shared expert built first and runs it during its read wait; the sum is the same.
            const shared: ?T = if (!wide) try mlp(g, lw.shared.?, x2) else null;
            const routed = try ex.call(g, lw.bank_layer.?, x2, r.indices, r.weights, next, if (shared) |sh| &[_]T{sh} else &.{});
            if (pt.enabled and prompt) _ = try pt.phase(g, &.{routed}, .routed);
            if (probe) |p| p.mark(l, .moe);
            break :blk try g.add(routed, shared orelse try mlp(g, lw.shared.?, x2));
        };
        if (pt.enabled and prompt and !added_h1) _ = try pt.phase(g, &.{f}, .mlp);
        if (pt.enabled and prompt and added_h1 and lw.dense != null) _ = try pt.phase(g, &.{f}, .mlp);
        const next_h = g.keep(if (added_h1) f else try g.add(h1, f));
        var cap_now: ?T = null;
        if (cap_i < want.capture_layers.len and want.capture_layers[cap_i] == l) {
            const cap_arr = if (want.capture_from_row > 0)
                try g.take(next_h, try g.arange(@floatFromInt(want.capture_from_row), @floatFromInt(rows), 1, .uint32), 0)
            else
                next_h;
            const kept_cap = g.keep(cap_arr);
            captures[cap_i] = kept_cap;
            cap_i += 1;
            cap_now = kept_cap;
        }
        // Batched decode/verify commits: layer 0 (and layer 3, first sparse layer) commit immediately so the GPU never
        // starves at the start of a step, then batch every `stride` layers, always committing the final layer.
        if (on_fused or exact or (!prompt and lw.dense != null and stride > 1)) {
            since_commit += 1;
            const early = li == 0;
            if (early or since_commit >= stride) {
                try g.asyncEval(&.{next_h});
                since_commit = 0;
            }
        }
        if (prompt) {
            var bufs: [4]T = undefined;
            var evals: std.ArrayList(T) = .empty;
            defer evals.deinit(a);
            try evals.append(a, next_h);
            if (cap_now) |cn| if (want.capture_from_row > 0) try evals.append(a, cn);
            try evals.appendSlice(a, cache.buffers(l, &bufs));
            for (carry.topk) |t| if (t) |x_| try evals.append(a, x_);
            try g.asyncEval(evals.items);
            if (pt.enabled) _ = try pt.phase(g, &.{}, .rest);
        }
        g.release(h);
        h = next_h;
        g.resetTo(m);
    }
    cache.commit(rows);
    if (!want.verify and !want.hidden) return .{ .logits = g.keep(try head(g, c, w, h)), .captures = captures, .n_captures = cap_i };
    // Row by row the same as `head`: the final norm per row, the head over the rows wanted.
    const normed = try rmsNorm(g, h, w.norm, c.rms_norm_eps);
    const n: c_int = @intCast(rows);
    const lg = try qlinear(g, if (want.verify) normed else try g.slice(normed, &.{ n - 1, 0 }, &.{ n, @intCast(c.hidden_size) }, &.{ 1, 1 }), w.lm_head);
    return .{ .logits = g.keep(lg), .hidden = if (want.hidden) g.keep(normed) else null, .captures = captures, .n_captures = cap_i };
}

/// A row-exact verify's routed layer: when every expert is resident (`ex.fusedRows`) routes all `rows` in one call
/// (bit-exact multi-row fused router) and executes expert-deduplicated multi-row `dec_up_mr` + `dec_down_mr` (0 host
/// barriers, shared expert and colliding routed experts read ONCE, 100% bit-identical to serial 1-row). Falls back
/// row-by-row on non-resident layers.
pub const MoeRowsResult = struct { y: T, added_res: bool };

pub fn moeRows(g: *G, c: *const glm.Config, lw: *const Layer, x2: T, rows: u32, ex: anytype, rt: Routes, h1: T) !MoeRowsResult {
    if (comptime @hasDecl(ExOf(@TypeOf(ex)), "fusedRowsRes")) {
        if (rows >= 2 and rows <= 16) {
            const r_mr = if (rt.router != null)
                try routeRow(g, c, lw.router.?, x2, rt.router)
            else blk: {
                var id_p: [16]T = undefined;
                var wt_p: [16]T = undefined;
                for (0..rows) |i| {
                    const ir: c_int = @intCast(i);
                    const ri = try route(g, c, lw.router.?, try rowSlice(g, x2, ir, ir + 1));
                    id_p[i] = ri.indices;
                    wt_p[i] = ri.weights;
                }
                break :blk Routing{ .indices = try g.concat(id_p[0..rows], 0), .weights = try g.concat(wt_p[0..rows], 0) };
            };
            if (try ex.fusedRowsRes(g, lw.bank_layer.?, x2, r_mr.indices, r_mr.weights, lw.shared.?, h1)) |y| {
                return .{ .y = y, .added_res = true };
            }
        }
    }
    var parts: [16]T = undefined;
    std.debug.assert(rows <= parts.len);
    for (parts[0..rows], 0..) |*p, i| {
        const ir: c_int = @intCast(i);
        const xi = try rowSlice(g, x2, ir, ir + 1);
        const r = try routeRow(g, c, lw.router.?, xi, rt.router);
        if (comptime @hasDecl(ExOf(@TypeOf(ex)), "fusedRow")) {
            if (try ex.fusedRow(g, lw.bank_layer.?, xi, r.indices, r.weights, lw.shared.?)) |y| {
                p.* = y;
                continue;
            }
        }
        const shared = try mlp(g, lw.shared.?, xi);
        const routed = try ex.call(g, lw.bank_layer.?, xi, r.indices, r.weights, null, &[_]T{shared});
        p.* = try g.add(routed, shared);
    }
    return .{ .y = try g.concat(parts[0..rows], 0), .added_res = false };
}

const testing = std.testing;

/// The head dims and the top-k of a test trunk: the DSA kernels' test (`kernel_dims`) or GLM-5.3's (`glm53_dims`).
const AttnDims = struct { nope: u32, v: u32, topk: u32, index_heads: u32 = 4 };
const kernel_dims: AttnDims = .{ .nope = 64, .v = 64, .topk = 64 };
const glm53_dims: AttnDims = .{ .nope = 192, .v = 256, .topk = 2048 };

/// A small trunk at the DSA kernels' dims: 64 heads, the 512-wide latent with a 64-wide roped key, 4 indexer heads of
/// 128, `d`'s head dims and top-k; a full layer and a shared one (the routed third is never run), every projection
/// 8-bit affine.
fn kernelDimsConfigJson(a: std.mem.Allocator, d: AttnDims) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"model_type\":\"glm_moe_dsa\",\"attention_bias\":false,\"eos_token_id\":[1],\"first_k_dense_replace\":2,\"hidden_act\":\"silu\"," ++
        "\"hidden_size\":128,\"index_head_dim\":128,\"index_n_heads\":{d},\"index_topk\":{d},\"indexer_rope_interleave\":true,\"intermediate_size\":128,\"kv_lora_rank\":512," ++
        "\"max_position_embeddings\":4096,\"moe_intermediate_size\":64,\"moe_layer_freq\":1,\"n_group\":1,\"n_routed_experts\":16,\"n_shared_experts\":1,\"norm_topk_prob\":true," ++
        "\"num_attention_heads\":64,\"num_experts_per_tok\":8,\"num_hidden_layers\":3,\"num_key_value_heads\":64,\"q_lora_rank\":64,\"qk_nope_head_dim\":{d},\"qk_rope_head_dim\":64," ++
        "\"rms_norm_eps\":1e-05,\"rope_interleave\":true,\"rope_parameters\":{{\"rope_theta\":10000,\"rope_type\":\"default\"}},\"routed_scaling_factor\":2.5,\"scoring_func\":\"sigmoid\"," ++
        "\"tie_word_embeddings\":false,\"topk_group\":1,\"topk_method\":\"noaux_tc\",\"v_head_dim\":{d},\"vocab_size\":256," ++
        "\"indexer_types\":[\"full\",\"shared\",\"shared\"],\"mlp_layer_types\":[\"dense\",\"dense\",\"sparse\"],\"quantization\":{{\"group_size\":64,\"bits\":8}}}}", .{ d.index_heads, d.topk, d.nope, d.v });
}

const TestWeights = struct {
    rand: std.Random,

    fn dense(tw: TestWeights, g: *G, shape: []const c_int, sd: f32) !T {
        var n: usize = 1;
        for (shape) |d| n *= @intCast(d);
        const v = try testing.allocator.alloc(f32, n);
        defer testing.allocator.free(v);
        for (v) |*x| x.* = tw.rand.floatNorm(f32) * sd;
        return g.astype(try g.hostArray(std.mem.sliceAsBytes(v), shape, .float32), .bfloat16);
    }

    fn quant(tw: TestWeights, g: *G, shape: []const c_int, sd: f32) !QLinear {
        const parts = try ops.quantizeAffine(g, try tw.dense(g, shape, sd), glm.group_size, 8);
        return .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 8 };
    }

    /// The attention of a full layer and a shared one at `c`'s dims (unit norms).
    fn attentionLayers(tw: TestWeights, g: *G, c: *const glm.Config) ![2]Layer {
        const h: c_int = @intCast(c.n_heads);
        const hid: c_int = @intCast(c.hidden_size);
        const ql: c_int = @intCast(c.q_lora_rank);
        const kvr: c_int = @intCast(c.kv_lora_rank);
        const nope: c_int = @intCast(c.qk_nope_head_dim);
        const qhd: c_int = @intCast(c.qHeadDim());
        const vd: c_int = @intCast(c.v_head_dim);
        const ih: c_int = @intCast(c.index_n_heads);
        const ihd: c_int = @intCast(c.index_head_dim);
        var layers: [2]Layer = undefined;
        for (&layers, 0..) |*lw, l| {
            lw.* = .{
                .input_norm = try g.ones(&.{hid}, .bfloat16),
                .post_norm = try g.ones(&.{hid}, .bfloat16),
                .q_a = try tw.quant(g, &.{ ql, hid }, 0.1),
                .q_a_norm = try g.ones(&.{ql}, .bfloat16),
                .q_b = try tw.quant(g, &.{ h * qhd, ql }, 0.15),
                .kv_a = try tw.quant(g, &.{ kvr + @as(c_int, @intCast(c.qk_rope_head_dim)), hid }, 0.1),
                .kv_a_norm = try g.ones(&.{kvr}, .bfloat16),
                .embed_q = try tw.quant(g, &.{ h, kvr, nope }, 0.15),
                .unembed_out = try tw.quant(g, &.{ h, vd, kvr }, 0.05),
                .o = try tw.quant(g, &.{ hid, h * vd }, 0.02),
            };
            if (l == 0) lw.indexer = .{
                .wq_b = QLinear.dense(try tw.dense(g, &.{ ih * ihd, ql }, 0.15)),
                .wk = QLinear.dense(try tw.dense(g, &.{ ihd, hid }, 0.1)),
                .k_norm_w = try g.ones(&.{ihd}, .bfloat16),
                .k_norm_b = try g.zeros(&.{ihd}, .bfloat16),
                .weights_proj = QLinear.dense(try tw.dense(g, &.{ ih, hid }, 0.1)),
            };
        }
        return layers;
    }
};

test "glm wave probe: a layer's stages are its rises over the layer's start; the line carries every layer" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var p: WaveProbe = .{};
    p.call(16387, 16387);
    p.layers[0] = .{ .start = 197_000_000_000, .attn = 4_000_000_000, .moe = 9_000_000_000, .tail = 6_000_000_000, .cache = 17_000_000_000, .cache_start = 17_100_000_000, .footprint = 214_800_000_000, .fp = .{ 218_000_000_000, 221_000_000_000, 219_000_000_000 } };
    p.layers[1] = .{ .start = 198_000_000_000, .attn = 3_000_000_000 };
    p.n = 2;
    p.peak = 207_000_000_000;
    p.footprint_peak = 221_000_000_000;
    const s = try std.fmt.allocPrint(testing.allocator, "{f}", .{p});
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("{\"rows\":16387,\"positions\":16387,\"peak\":207000000000,\"footprint_peak\":221000000000,\"layers\":[[197000000000,4000000000,9000000000,6000000000,17000000000,17100000000,214800000000,218000000000,221000000000,219000000000],[198000000000,3000000000,0,0,0,0,0,0,0,0]]}", s);
    // A new call starts the layers over.
    p.call(2048, 18435);
    try testing.expectEqual(@as(u32, 0), p.n);
}

test "glm attention: a prompt on the DSA kernels selects the reference's keys and matches its prompt form" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const text = try kernelDimsConfigJson(a, kernel_dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    try testing.expect(glm.dsaKernelsFit(&c));
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!try dsaKernelsRun(a, s, &c)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    // The top-k kernels the served route builds on a GPU stream, in both arms (the selection's route).
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const ks: topk_mod.Kernels = .{ .bound = &tset.bound };
    var prng = std.Random.DefaultPrng.init(53);
    const tw: TestWeights = .{ .rand = prng.random() };
    const hid: c_int = @intCast(c.hidden_size);
    const layers = try tw.attentionLayers(&g, &c);
    // Two prompt calls (200 rows, then 40 more): spans past the top-k, the selection carried to the shared layer.
    const calls = [_][2]u32{ .{ 0, 200 }, .{ 200, 40 } };
    var xs: [calls.len]T = undefined;
    for (&xs, calls) |*x, cl| x.* = try tw.dense(&g, &.{ @intCast(cl[1]), hid }, 1);
    var outs: [2][calls.len * 2][]f32 = undefined;
    var sel: [2][]u32 = undefined;
    for ([_]bool{ false, true }, 0..) |kernels, arm| {
        var cache = try Cache.init(a, &c, 256);
        defer cache.deinit(&g);
        for (calls, xs, 0..) |cl, x, ci| {
            var carry = try Carry.init(a, &c, cl[1], cl[0] + cl[1], kernels);
            defer carry.deinit(&g);
            for (&layers, 0..) |*lw, l| {
                const y = try attention(&g, &c, lw, @intCast(l), x, cl[0], cl[1], &cache, &carry, .auto, kernels, &ks);
                const yf = try g.astype(y, .float32);
                outs[arm][ci * 2 + l] = try testing.allocator.alloc(f32, @intCast(g.shapeOf(yf).numel()));
                _ = try g.hostF32(yf, outs[arm][ci * 2 + l]);
                if (ci == 0 and l == 0) {
                    // The first call's selection, each row's ids sorted (a row that reaches fewer keys than the top-k
                    // also holds keys past it, which neither form attends: those rows are not compared).
                    var ids: std.ArrayList(T) = .empty;
                    defer ids.deinit(a);
                    for (carry.topk) |t| try ids.append(a, try g.reshape(t.?, &.{ -1, @intCast(c.index_topk) }));
                    const all = try g.sort(try g.astype(try g.concat(ids.items, 0), .uint32), -1);
                    sel[arm] = try a.alloc(u32, cl[1] * c.index_topk);
                    _ = try g.hostU32(all, sel[arm]);
                }
            }
            cache.commit(cl[1]);
        }
    }
    defer for (outs) |arm| for (arm) |o| a.free(o);
    defer for (sel) |x| a.free(x);
    const reach = (c.index_topk - 1) * c.index_topk;
    try testing.expectEqualSlices(u32, sel[0][reach..], sel[1][reach..]);
    for (outs[0], outs[1], 0..) |ref, got, i| {
        var dot: f64 = 0;
        var nr: f64 = 0;
        var ng: f64 = 0;
        var maxd: f32 = 0;
        var maxr: f32 = 0;
        for (ref, got) |r, x| {
            dot += r * x;
            nr += r * r;
            ng += x * x;
            maxd = @max(maxd, @abs(r - x));
            maxr = @max(maxr, @abs(r));
        }
        const cos = dot / @sqrt(nr * ng);
        std.debug.print("glm attention kernels vs reference form, call {d} layer {d}: cos {d:.6}, max |d| {d:.4} (output up to {d:.3})\n", .{ i / 2, i % 2, cos, maxd, maxr });
        try testing.expect(cos > 0.999 and maxd <= 0.05 * maxr);
    }
}

test "glm attention: the reference indexer's top-k is the top-k kernel's (int32 ids) and argpartition's ids in its order, over a verify's rows and a prompt's blocks, at GLM-5.3's top-k" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const text = try kernelDimsConfigJson(a, glm53_dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const ks: topk_mod.Kernels = .{ .bound = &tset.bound };
    var prng = std.Random.DefaultPrng.init(57);
    const tw: TestWeights = .{ .rand = prng.random() };
    const hid: c_int = @intCast(c.hidden_size);
    const ih: c_int = @intCast(c.index_n_heads);
    const layers = try tw.attentionLayers(&g, &c);
    const lw = &layers[0];
    const ix = lw.indexer.?;
    const topk = c.index_topk;
    // A verify of 4 rows past three top-ks of keys (one block per row), and a prompt of 96 rows past the top-k.
    const calls = [_]struct { start: u32, rows: u32, verify: bool }{ .{ .start = 3 * topk + 100, .rows = 4, .verify = true }, .{ .start = topk + 40, .rows = 96, .verify = false } };
    var checked: usize = 0;
    for (calls) |cl| {
        const m = g.mark();
        defer g.resetTo(m);
        var cache = try Cache.init(a, &c, cl.start + cl.rows);
        defer cache.deinit(&g);
        try cache.append(&g, 0, try tw.dense(&g, &.{ 1, @intCast(cl.start), @intCast(c.kv_lora_rank) }, 1), try tw.dense(&g, &.{ 1, @intCast(cl.start), @intCast(c.qk_rope_head_dim) }, 1), try tw.dense(&g, &.{ 1, @intCast(cl.start), @intCast(c.index_head_dim) }, 1));
        cache.commit(cl.start);
        const x = try tw.dense(&g, &.{ @intCast(cl.rows), hid }, 1);
        const q = try queryOf(&g, &c, lw, x, cl.start, cl.rows);
        const k = try keysOf(&g, &c, lw, x, cl.start, cl.rows);
        try cache.append(&g, 0, k.latent, k.k_pe, k.index);
        const ik_all = try cache.indexView(&g, 0);
        var carry = if (cl.verify) try Carry.perRow(a, cl.rows) else try Carry.init(a, &c, cl.rows, cl.start + cl.rows, false);
        defer carry.deinit(&g);
        try select(&g, &c, ix, x, q.iq.?, ik_all, null, cl.start, cl.rows, &carry, &ks);
        // The same scores through argpartition, each block masked causally (a call of several rows).
        const scale = std.math.pow(f64, @floatFromInt(c.index_n_heads), -0.5) * std.math.pow(f64, @floatFromInt(c.index_head_dim), -0.5);
        const wts = try g.mul(try g.astype(try ixLinear(&g, x, ix.weights_proj), .float32), try g.scalar(scale, .float32));
        const k32 = try g.astype(ik_all, .float32);
        for (0..carry.nBlocks()) |i| {
            const b0 = carry.bounds[i];
            const b1 = carry.bounds[i + 1];
            const nb = cl.start + b1;
            const qb = try g.astype(try rowSlice(&g, q.iq.?, @intCast(b0), @intCast(b1)), .float32);
            var sc = try g.maximum(try g.matmul(qb, try swapLast(&g, try rowSlice(&g, k32, 0, @intCast(nb)))), try g.scalar(0, .float32));
            const wb = try g.slice(wts, &.{ @intCast(b0), 0 }, &.{ @intCast(b1), ih }, &.{ 1, 1 });
            sc = try g.sum(try g.mul(sc, try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, ih, @intCast(b1 - b0), 1 })), 1, true);
            sc = try g.where(try causalMask(&g, cl.start + b0, b1 - b0, nb), sc, try g.scalar(-std.math.inf(f64), .float32));
            const kth: c_int = @intCast(nb - topk);
            const want = try lastSlice(&g, try g.argpartition(sc, kth, -1), kth, @intCast(nb));
            const got = carry.topk[i].?;
            try testing.expect(g.dtypeOf(got) == .int32);
            const n: usize = @intCast(g.shapeOf(want).numel());
            try testing.expectEqual(n, @as(usize, @intCast(g.shapeOf(got).numel())));
            const gv = try a.alloc(u32, 2 * n);
            defer a.free(gv);
            _ = try g.hostU32(try g.astype(got, .uint32), gv[0..n]);
            _ = try g.hostU32(try g.astype(want, .uint32), gv[n..]);
            try testing.expectEqualSlices(u32, gv[n..], gv[0..n]);
            checked += n;
        }
    }
    std.debug.print("glm attention: the reference indexer's top-k, {d} ids equal argpartition's in its order\n", .{checked});
}

test "glm attention: the verify's rows through embed_q and unembed_out at once equal the row-by-row absorbed attention bit for bit at GLM-5.3's head dims" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const text = try kernelDimsConfigJson(a, glm53_dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const ks: topk_mod.Kernels = .{ .bound = &tset.bound };
    var prng = std.Random.DefaultPrng.init(55);
    const tw: TestWeights = .{ .rand = prng.random() };
    const hid: c_int = @intCast(c.hidden_size);
    const heads: c_int = @intCast(c.n_heads);
    const vd: c_int = @intCast(c.v_head_dim);
    const layers = try tw.attentionLayers(&g, &c);
    // KV lanes past the top-k (every row selects), then two verifies of 4 rows; each arm from the same lanes.
    const n0: u32 = c.index_topk + 100;
    const rows: u32 = 4;
    var cache = try Cache.init(a, &c, n0 + 2 * rows);
    defer cache.deinit(&g);
    for (0..layers.len) |l| try cache.append(&g, @intCast(l), try tw.dense(&g, &.{ 1, @intCast(n0), @intCast(c.kv_lora_rank) }, 1), try tw.dense(&g, &.{ 1, @intCast(n0), @intCast(c.qk_rope_head_dim) }, 1), if (l == 0) try tw.dense(&g, &.{ 1, @intCast(n0), @intCast(c.index_head_dim) }, 1) else null);
    cache.commit(n0);
    const xs = [_]T{ try tw.dense(&g, &.{ @intCast(rows), hid }, 1), try tw.dense(&g, &.{ @intCast(rows), hid }, 1) };
    var outs: [2][xs.len * 2][]f32 = undefined;
    for (0..2) |arm| {
        cache.truncateTo(n0);
        for (xs, 0..) |x, vi| {
            const start = n0 + rows * @as(u32, @intCast(vi));
            var carry = try Carry.perRow(a, rows);
            defer carry.deinit(&g);
            for (&layers, 0..) |*lw, li| {
                const l: u32 = @intCast(li);
                const y = if (arm == 0) try attention(&g, &c, lw, l, x, start, rows, &cache, &carry, .per_row, false, &ks) else blk: {
                    // The row-by-row form: each row's absorbedRow, joined, through o.
                    const q = try queryOf(&g, &c, lw, x, start, rows);
                    const k = try keysOf(&g, &c, lw, x, start, rows);
                    try cache.append(&g, l, k.latent, k.k_pe, k.index);
                    const kv_all = try cache.latentView(&g, l);
                    const pe_all = try cache.ropeView(&g, l);
                    if (lw.indexer) |ix| try select(&g, &c, ix, x, q.iq.?, try cache.indexView(&g, l), null, start, rows, &carry, &ks);
                    var per: [rows]T = undefined;
                    for (&per, 0..) |*o, i| {
                        const r: c_int = @intCast(i);
                        const nk: c_int = @intCast(start + i + 1);
                        o.* = try absorbedRow(&g, &c, lw, try rowSlice(&g, q.q_nope, r, r + 1), try rowSlice(&g, q.q_pe, r, r + 1), try rowSlice(&g, kv_all, 0, nk), try rowSlice(&g, pe_all, 0, nk), carry.topk[i]);
                    }
                    const out = try g.concat(&per, 2);
                    break :blk try qlinear(&g, try g.reshape(try g.transposeAxes(out, &.{ 0, 2, 1, 3 }), &.{ @intCast(rows), heads * vd }), lw.o);
                };
                outs[arm][vi * 2 + li] = try a.alloc(f32, @intCast(g.shapeOf(y).numel()));
                _ = try g.hostF32(try g.astype(y, .float32), outs[arm][vi * 2 + li]);
            }
            cache.commit(rows);
        }
    }
    defer for (outs) |arm| for (arm) |o| a.free(o);
    // bf16 to f32 keeps every bit (both zeros apart): the outputs' bits compared.
    for (outs[0], outs[1]) |got, want| try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got)));
}

/// The median of `ts` in microseconds, over `per` layers.
fn medianUs(ts: []u64, per: usize) f64 {
    std.mem.sort(u64, ts, {}, std.sort.asc(u64));
    return @as(f64, @floatFromInt(ts[ts.len / 2])) / 1e3 / @as(f64, @floatFromInt(per));
}

test "glm indexer: the head sum's launch gives the op chain's maximum, multiply and sum bit for bit at GLM-5.3's 32 index heads" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const ks: topk_mod.Kernels = .{ .bound = &tset.bound };
    var prng = std.Random.DefaultPrng.init(67);
    const rand = prng.random();
    const heads = 32;
    var checked: usize = 0;
    // Products of every sign and scale (plain, a coarse grid with both zeros, 40 decades apart: sums that cancel and
    // round), head weights of both signs with a zero of each sign; key counts off the launch's four keys a simdgroup.
    for ([_]u32{ 2049, 2050, 2051, 4099, 8192, 70001, 131072 }) |n| for (0..3) |kind| {
        const m = g.mark();
        defer g.resetTo(m);
        const v = try a.alloc(f32, heads * n);
        defer a.free(v);
        for (v) |*x| x.* = switch (kind) {
            0 => rand.floatNorm(f32) * 3,
            1 => switch (rand.uintLessThan(u8, 4)) {
                0 => 0.0,
                1 => -0.0,
                else => @floor(rand.floatNorm(f32) * 4) / 4,
            },
            else => rand.floatNorm(f32) * std.math.pow(f32, 10, @floatFromInt(rand.intRangeAtMost(i8, -20, 20))),
        };
        var w: [heads]f32 = undefined;
        for (&w) |*x| x.* = rand.floatNorm(f32) * 0.02;
        w[3] = 0.0;
        w[17] = -0.0;
        const prod = try g.hostArray(std.mem.sliceAsBytes(v), &.{ 1, heads, 1, @intCast(n) }, .float32);
        const wb = try g.hostArray(std.mem.sliceAsBytes(&w), &.{ 1, heads }, .float32);
        const w4 = try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, heads, 1, 1 });
        const want = try g.sum(try g.mul(try g.maximum(prod, try g.scalar(0, .float32)), w4), 1, true);
        const got = try ks.headSum(&g, prod, wb);
        const gs = g.shapeOf(got);
        try testing.expectEqualSlices(c_int, &.{ 1, 1, 1, @intCast(n) }, gs.slice());
        const out = try a.alloc(f32, 2 * n);
        defer a.free(out);
        _ = try g.hostF32(got, out[0..n]);
        _ = try g.hostF32(want, out[n..]);
        try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(out[n..])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(out[0..n])));
        checked += n;
    };
    std.debug.print("glm indexer: the head sum, 0 of {d} scores differ from the op chain's bits\n", .{checked});
}

test "glm cache: the kept f32 index keys are the index lane's rows converted, follow its appends and truncations, and a resize drops them" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const text = try kernelDimsConfigJson(a, glm53_dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try G.init(a, s);
    defer g.deinit();
    var prng = std.Random.DefaultPrng.init(73);
    const tw: TestWeights = .{ .rand = prng.random() };
    const ihd: c_int = @intCast(c.index_head_dim);
    var cache = try Cache.init(a, &c, 64);
    defer cache.deinit(&g);
    cache.keep_f32 = true;
    const page = std.heap.pageSize();
    const Check = struct {
        /// The f32 keys' bits against the index lane's rows converted now.
        fn equal(gg: *G, ch: *Cache, rows: c_int, d: c_int) !void {
            const kept = try ch.indexF32View(gg, 0);
            try testing.expect(gg.dtypeOf(kept) == .float32);
            const ks = gg.shapeOf(kept);
            try testing.expectEqualSlices(c_int, &.{ 1, 1, rows, d }, ks.slice());
            const n: usize = @intCast(rows * d);
            const out = try testing.allocator.alloc(f32, 2 * n);
            defer testing.allocator.free(out);
            _ = try gg.hostF32(kept, out[0..n]);
            _ = try gg.hostF32(try gg.astype(try ch.indexView(gg, 0), .float32), out[n..]);
            try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(out[n..])), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(out[0..n])));
        }
        fn append(gg: *G, t: TestWeights, ch: *Cache, cc: *const glm.Config, rows: c_int) !void {
            try ch.append(gg, 0, try t.dense(gg, &.{ 1, rows, @intCast(cc.kv_lora_rank) }, 1), try t.dense(gg, &.{ 1, rows, @intCast(cc.qk_rope_head_dim) }, 1), try t.dense(gg, &.{ 1, rows, @intCast(cc.index_head_dim) }, 1));
            ch.commit(@intCast(rows));
        }
    };
    try Check.append(&g, tw, &cache, &c, 10);
    const lanes = cache.allocatedBytes(page);
    try Check.equal(&g, &cache, 10, ihd);
    try testing.expectEqual(lanes + cache_mod.bufferBytes(64 * 4 * @as(u64, c.index_head_dim), page), cache.allocatedBytes(page));
    try Check.append(&g, tw, &cache, &c, 3);
    try Check.equal(&g, &cache, 13, ihd);
    // Other rows after a truncation: the kept keys past it are converted again.
    cache.truncateTo(5);
    try Check.append(&g, tw, &cache, &c, 2);
    try Check.equal(&g, &cache, 7, ihd);
    try cache.resize(&g, 128);
    try testing.expect(cache.index_f32[0].?.buf == null);
    // The handover's conversion, and the prompt's free.
    try cache.keepF32(&g);
    try testing.expectEqual(@as(u32, 7), cache.index_f32[0].?.len);
    try Check.equal(&g, &cache, 7, ihd);
    cache.dropF32(&g);
    try testing.expect(!cache.keep_f32 and cache.index_f32[0].?.buf == null);
}

test "glm indexer: a decode row on the fused route (the head sum, the parallel selection) selects the stock route's ids in its order at GLM-5.3's index dims" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    var dims = glm53_dims;
    dims.index_heads = 32;
    const text = try kernelDimsConfigJson(a, dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const stock: topk_mod.Kernels = .{ .bound = &tset.bound };
    const fused: topk_mod.Kernels = .{ .bound = &tset.bound, .parallel = true, .head_sum = true };
    var prng = std.Random.DefaultPrng.init(71);
    const tw: TestWeights = .{ .rand = prng.random() };
    const layers = try tw.attentionLayers(&g, &c);
    const lw = &layers[0];
    const topk = c.index_topk;
    var checked: usize = 0;
    // Below the parallel selection's floor (the head sum, then the one-threadgroup launch) and above it; the second
    // call's keys repeat one row (thousands of equal scores at the threshold).
    for ([_]struct { start: u32, equal: bool }{ .{ .start = 3000, .equal = false }, .{ .start = 40000, .equal = false }, .{ .start = 40000, .equal = true } }) |cl| {
        const m = g.mark();
        defer g.resetTo(m);
        var cache = try Cache.init(a, &c, cl.start + 1);
        defer cache.deinit(&g);
        const ihd: c_int = @intCast(c.index_head_dim);
        const keys = if (cl.equal) try g.broadcastTo(try tw.dense(&g, &.{ 1, 1, ihd }, 1), &.{ 1, @intCast(cl.start), ihd }) else try tw.dense(&g, &.{ 1, @intCast(cl.start), ihd }, 1);
        try cache.append(&g, 0, try tw.dense(&g, &.{ 1, @intCast(cl.start), @intCast(c.kv_lora_rank) }, 1), try tw.dense(&g, &.{ 1, @intCast(cl.start), @intCast(c.qk_rope_head_dim) }, 1), keys);
        cache.commit(cl.start);
        const x = try tw.dense(&g, &.{ 1, @intCast(c.hidden_size) }, 1);
        const q = try queryOf(&g, &c, lw, x, cl.start, 1);
        const k = try keysOf(&g, &c, lw, x, cl.start, 1);
        try cache.append(&g, 0, k.latent, k.k_pe, k.index);
        const ik_all = try cache.indexView(&g, 0);
        // The stock route, the fused one, and the fused one over the f32 keys the cache keeps.
        var ids: [3][2048]u32 = undefined;
        for ([_]*const topk_mod.Kernels{ &stock, &fused, &fused }, &ids, 0..) |tk, *out, arm| {
            var carry = try Carry.init(a, &c, 1, cl.start + 1, false);
            defer carry.deinit(&g);
            try select(&g, &c, lw.indexer.?, x, q.iq.?, ik_all, if (arm == 2) try cache.indexF32View(&g, 0) else null, cl.start, 1, &carry, tk);
            const got = carry.topk[0].?;
            try testing.expect(g.dtypeOf(got) == .int32);
            const gs = g.shapeOf(got);
            try testing.expectEqualSlices(c_int, &.{ 1, 1, 1, @intCast(topk) }, gs.slice());
            _ = try g.hostU32(try g.astype(got, .uint32), out);
        }
        try testing.expectEqualSlices(u32, &ids[0], &ids[1]);
        try testing.expectEqualSlices(u32, &ids[0], &ids[2]);
        checked += 2 * topk;
    }
    std.debug.print("glm indexer: the fused route's selection, {d} ids equal the stock route's in its order\n", .{checked});
}

test "glm indexer: one decode row's score chain and selection by context, stock and fused, 21 full layers an evaluation (the split)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    const ks: topk_mod.Kernels = .{ .bound = &tset.bound };
    var prng = std.Random.DefaultPrng.init(61);
    const tw: TestWeights = .{ .rand = prng.random() };
    const ih: c_int = 32;
    const ihd: c_int = 128;
    const k: u32 = 2048;
    // GLM-5.3's full layers: each part built 21 times in one graph, a layer's small input (its query, its head
    // weights, or the scores a selection reads) waiting for the layer before as in a decode step, evaluated once.
    // `chain` is that wait alone (the same in every part).
    const layers = 21;
    const Part = enum { chain, matmul, tail, head_sum, scores, scores_fused, scores_f32_keys, topk, select, both, both_fused, both_f32_keys };
    const reps = 15;
    for ([_]u32{ 8192, 32768, 131072, 262144 }) |n| {
        const m = g.mark();
        defer g.resetTo(m);
        const keys = try tw.dense(&g, &.{ 1, 1, @intCast(n), ihd }, 1);
        const q = try g.astype(try tw.dense(&g, &.{ 1, ih, 1, ihd }, 1), .float32);
        const wb = try g.astype(try tw.dense(&g, &.{ 1, ih }, 0.02), .float32);
        // The kept f32 keys as the cache hands them: the first rows of a longer buffer.
        const lane32 = try g.astype(try g.concat(&.{ try g.reshape(keys, &.{ 1, @intCast(n), ihd }), try g.zeros(&.{ 1, 64, ihd }, .bfloat16) }, 1), .float32);
        try g.evalAll(&.{lane32});
        const keys32 = try g.reshape(try g.slice(lane32, &.{ 0, 0, 0 }, &.{ 1, @intCast(n), ihd }, &.{ 1, 1, 1 }), &.{ 1, 1, @intCast(n), ihd });
        const zero = try g.scalar(0, .float32);
        const prod = try g.matmul(q, try swapLast(&g, keys32));
        const row = try g.sum(try g.mul(try g.maximum(prod, zero), try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, ih, 1, 1 })), 1, true);
        try g.evalAll(&.{ keys, q, wb, prod, row });
        var ts: [std.meta.fieldNames(Part).len][reps]u64 = undefined;
        for (0..reps) |rep| for (std.enums.values(Part)) |p| {
            const mk = g.mark();
            defer g.resetTo(mk);
            var outs: [layers]T = undefined;
            const t0: u64 = @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds);
            // 0 from the layer before: its first value times zero (scores and ids are finite).
            var dep = zero;
            for (&outs) |*o| {
                const ql = try g.add(q, dep);
                const wl = try g.add(wb, dep);
                const w4 = try g.reshape(try g.transposeAxes(wl, &.{ 1, 0 }), &.{ 1, ih, 1, 1 });
                o.* = switch (p) {
                    .chain => ql,
                    .matmul => try g.matmul(ql, try swapLast(&g, keys32)),
                    .tail => try g.sum(try g.mul(try g.maximum(prod, zero), w4), 1, true),
                    .head_sum => try ks.headSum(&g, prod, wl),
                    .topk => try ks.topkRows(&g, &.{try g.add(row, dep)}, k),
                    .select => try ks.selectRow(&g, try g.add(row, dep), k),
                    .scores, .scores_fused, .scores_f32_keys, .both, .both_fused, .both_f32_keys => blk: {
                        const kept = p == .scores_f32_keys or p == .both_f32_keys;
                        const stock = p == .scores or p == .both;
                        const pr = try g.matmul(ql, try swapLast(&g, if (kept) keys32 else try g.astype(keys, .float32)));
                        const sc = if (stock) try g.sum(try g.mul(try g.maximum(pr, zero), w4), 1, true) else try ks.headSum(&g, pr, wl);
                        break :blk switch (p) {
                            .both => try ks.topkRows(&g, &.{sc}, k),
                            .both_fused, .both_f32_keys => try ks.selectRow(&g, sc, k),
                            else => sc,
                        };
                    },
                };
                dep = try g.mul(try g.astype(try g.slice(try g.reshape(o.*, &.{-1}), &.{0}, &.{1}, &.{1}), .float32), zero);
            }
            try g.evalAll(&outs);
            ts[@intFromEnum(p)][rep] = @as(u64, @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds)) - t0;
        };
        var us: [ts.len]f64 = undefined;
        for (&us, &ts) |*u, *t| u.* = medianUs(t, layers);
        std.debug.print("GLM-IDX split, {d} keys, us a full layer (the wait alone {d:.0}): matmul {d:.0}, relu-weight-sum {d:.0} (head sum launch {d:.0}); scores {d:.0} (head sum {d:.0}; and f32 keys kept {d:.0}); top-k {d:.0} (parallel selection {d:.0}); scores and top-k {d:.0} (head sum and parallel selection {d:.0}; and f32 keys kept {d:.0})\n", .{ n, us[0], us[1], us[2], us[3], us[4], us[5], us[6], us[7], us[8], us[9], us[10], us[11] });
    }
}

test "glm nax decode: zero-copy sparse MLA (attn_qk/sm/pv) and multi-row bf16 indexer (idx_score) match reference and are bit-exact across R=1..8" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const text = try kernelDimsConfigJson(a, glm53_dims);
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    if (!mlx.streamIsGpu(s) or !try dsaKernelsRun(a, s, &c)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    const tset = try trunk_kernels.openForTest(a, s);
    defer tset.deinit();
    var prng = std.Random.DefaultPrng.init(0x53d);
    const tw: TestWeights = .{ .rand = prng.random() };
    const heads: c_int = 64;
    const kvr: c_int = 512;
    const rp: c_int = 64;

    // 1) Test naxAbsorbedLatent: both causal (use_idx=0, L_kv=300) and sparse (use_idx=1, K_sel=2048, L_kv=3000) for R=1,4,8.
    for ([_]struct { l_kv: u32, use_idx: bool }{ .{ .l_kv = 300, .use_idx = false }, .{ .l_kv = 3000, .use_idx = true } }) |cs| {
        const m = g.mark();
        defer g.resetTo(m);
        const rows: u32 = 8;
        const start: u32 = cs.l_kv - rows;
        const q_lat = try tw.dense(&g, &.{ @intCast(rows), heads, kvr }, 0.3);
        const q_pe = try tw.dense(&g, &.{ 1, heads, @intCast(rows), rp }, 0.3);
        const kv = try tw.dense(&g, &.{ 1, 1, @intCast(cs.l_kv), kvr }, 0.3);
        const pe = try tw.dense(&g, &.{ 1, 1, @intCast(cs.l_kv), rp }, 0.3);
        var idx_opt: ?T = null;
        if (cs.use_idx) {
            const iv = try a.alloc(i32, rows * c.index_topk);
            defer a.free(iv);
            for (0..rows) |r| {
                for (0..c.index_topk) |j| iv[r * c.index_topk + j] = @intCast((j + r * 37) % (start + r + 1));
            }
            idx_opt = try g.hostArray(std.mem.sliceAsBytes(iv), &.{ @intCast(rows), @intCast(c.index_topk) }, .int32);
        }
        const got_mr = try naxAbsorbedLatent(&g, &c, &tset.bound, q_lat, q_pe, kv, pe, start, rows, idx_opt);
        var serial_parts: [8]T = undefined;
        var ref_parts: [8]T = undefined;
        for (0..rows) |r| {
            const ri: c_int = @intCast(r);
            const ql1 = try g.slice(q_lat, &.{ ri, 0, 0 }, &.{ ri + 1, heads, kvr }, &.{ 1, 1, 1 });
            const qp1 = try rowSlice(&g, q_pe, ri, ri + 1);
            const idx1 = if (idx_opt) |id| try g.slice(id, &.{ ri, 0 }, &.{ ri + 1, @intCast(c.index_topk) }, &.{ 1, 1 }) else null;
            const nk_r: c_int = @intCast(start + r + 1);
            serial_parts[r] = try naxAbsorbedLatent(&g, &c, &tset.bound, ql1, qp1, kv, pe, start + @as(u32, @intCast(r)), 1, idx1);
            const ref1 = try absorbedLatent(&g, &c, try g.reshape(ql1, &.{ 1, heads, 1, kvr }), qp1, try rowSlice(&g, kv, 0, nk_r), try rowSlice(&g, pe, 0, nk_r), if (idx1) |id| try g.reshape(id, &.{ 1, 1, 1, @intCast(c.index_topk) }) else null);
            ref_parts[r] = try g.reshape(ref1, &.{ 1, heads, kvr });
        }
        const got_s = try g.concat(serial_parts[0..rows], 0);
        const want = try g.concat(ref_parts[0..rows], 0);
        try g.evalAll(&.{ got_mr, got_s, want });
        // Bit-identical between R=8 batched and R=1 serial!
        const b_mr = std.mem.bytesAsSlice(u16, try g.hostBytes(got_mr));
        const b_s = std.mem.bytesAsSlice(u16, try g.hostBytes(got_s));
        var bit_diff: usize = 0;
        for (b_mr, b_s, 0..) |p, q, idx_i| {
            if (p != q) {
                if (bit_diff < 10) {
                    const rr = idx_i / @as(usize, @intCast(heads * kvr));
                    const rem = idx_i % @as(usize, @intCast(heads * kvr));
                    std.debug.print("  diff[{d}] r={d} h={d} d={d}: mr=0x{x:0>4} s=0x{x:0>4}\n", .{ bit_diff, rr, rem / @as(usize, @intCast(kvr)), rem % @as(usize, @intCast(kvr)), p, q });
                }
                bit_diff += 1;
            }
        }
        // Numeric closeness vs absorbedLatent reference:
        const n_el: usize = rows * @as(usize, @intCast(heads * kvr));
        const fm = try a.alloc(f32, n_el);
        defer a.free(fm);
        const fw = try a.alloc(f32, n_el);
        defer a.free(fw);
        _ = try g.hostF32(try g.astype(got_mr, .float32), fm);
        _ = try g.hostF32(try g.astype(want, .float32), fw);
        var max_err: f32 = 0;
        for (fm, fw) |x, y| max_err = @max(max_err, @abs(x - y));
        std.debug.print("GLM-NAX-ATTN (use_idx={} L={d} R={d}): R-vs-1 bit_diff={d}, max_abs_err vs ref={d:.5}\n", .{ cs.use_idx, cs.l_kv, rows, bit_diff, max_err });
        try testing.expectEqual(@as(usize, 0), bit_diff);
        try testing.expect(max_err < 0.02);
    }

    // 2) Test glm_moe_dsa_idx_score: R=4 vs R=1 bit-identical, and close to f32 reference!
    {
        const m = g.mark();
        defer g.resetTo(m);
        const rows: u32 = 4;
        const l_kv: u32 = 4096;
        const start: u32 = l_kv - rows;
        const iq = try tw.dense(&g, &.{ 1, 32, @intCast(rows), 128 }, 0.3);
        const wts = try g.astype(try tw.dense(&g, &.{ @intCast(rows), 32 }, 0.05), .float32);
        const ik = try tw.dense(&g, &.{ 1, 1, @intCast(l_kv), 128 }, 0.3);
        const ks: topk_mod.Kernels = .{ .bound = &tset.bound, .idx_score = true };
        const got_mr = try ks.scoreRows(&g, iq, wts, ik, start);
        var serial_s: [4]T = undefined;
        for (0..rows) |r| {
            const ri: c_int = @intCast(r);
            const iq1 = try rowSlice(&g, iq, ri, ri + 1);
            const w1 = try g.slice(wts, &.{ ri, 0 }, &.{ ri + 1, 32 }, &.{ 1, 1 });
            serial_s[r] = try ks.scoreRows(&g, iq1, w1, ik, start + @as(u32, @intCast(r)));
        }
        const got_s = try g.concat(serial_s[0..rows], 1);
        // Reference f32 matmul + relu + weighted sum
        const iq32 = try g.astype(iq, .float32);
        const ik32 = try g.astype(ik, .float32);
        const prod = try g.matmul(iq32, try swapLast(&g, ik32));
        const w4 = try g.reshape(try g.transposeAxes(wts, &.{ 1, 0 }), &.{ 1, 32, @intCast(rows), 1 });
        const ref = try g.reshape(try g.sum(try g.mul(try g.maximum(prod, try g.scalar(0, .float32)), w4), 1, true), &.{ 1, @intCast(rows), @intCast(l_kv) });
        try g.evalAll(&.{ got_mr, got_s, ref });
        const bm = std.mem.bytesAsSlice(u32, try g.hostBytes(got_mr));
        const bs = std.mem.bytesAsSlice(u32, try g.hostBytes(got_s));
        var bit_diff: usize = 0;
        for (bm, bs) |p, q| bit_diff += @intFromBool(p != q);
        try testing.expectEqual(@as(usize, 0), bit_diff);
        const n_el: usize = rows * l_kv;
        const fm = try a.alloc(f32, n_el);
        defer a.free(fm);
        const fr = try a.alloc(f32, n_el);
        defer a.free(fr);
        _ = try g.hostF32(got_mr, fm);
        _ = try g.hostF32(ref, fr);
        var max_err: f32 = 0;
        for (0..rows) |r| {
            const seen = start + r + 1;
            for (0..seen) |j| max_err = @max(max_err, @abs(fm[r * l_kv + j] - fr[r * l_kv + j]));
            for (seen..l_kv) |j| try testing.expect(std.math.isNegativeInf(fm[r * l_kv + j]));
        }
        std.debug.print("GLM-NAX-IDX (L={d} R={d}): R-vs-1 bit_diff={d}, max_abs_err vs f32 ref={d:.6}\n", .{ l_kv, rows, bit_diff, max_err });
        try testing.expect(max_err < 1e-3);
    }
}
