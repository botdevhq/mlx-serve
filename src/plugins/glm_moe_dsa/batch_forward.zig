//! Bit-exact batched multi-slot decode forward for fully-resident GLM-5.3 packs (`B = 2..8` independent slots,
//! each at its own RoPE position `starts[i]` and its own `Cache`): shares every linear projection (`vqmv_in`,
//! `vqmv_qb`, `vqmv3d` for `embed_q`/`unembed_out`, `vqmv` with fused residual add for `o_proj`, dense MLP,
//! `lm_head`) and expert-deduplicated MoE (`fusedRowsRes`) across all `B` slots in one forward pass while keeping
//! per-slot RoPE, per-slot KV append, per-slot DSA indexer selection, and per-slot sparse MLA attention, matching
//! 1-row serial `graph.forwardRows` bit for bit.

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const glm = @import("glm_moe_dsa.zig");
const graph = @import("graph.zig");
const topk_mod = @import("topk.zig");
const trunk_kernels = @import("trunk_kernels.zig");
const rowexact = @import("rowexact.zig");

const G = graph.G;
const T = G.T;
const Cache = graph.Cache;
const Weights = graph.Weights;
const Layer = graph.Layer;
const Routes = graph.Routes;
const Want = graph.Want;
const Out = graph.Out;

pub const max_batch_slots: usize = 8;

/// Run one decode step across `B` independent slots (`2 <= B <= 8`): slot `i` forwards token `ids[i]` at RoPE
/// offset `starts[i]` against `caches[i]`. Returns kept `[B, vocab]` logits, optional `[B, hidden]` final-normed
/// hidden (`want.hidden`), and optional `[B, hidden]` layer captures (`want.capture_layers`).
pub fn forwardBatchedSlots(
    g: *G,
    a: std.mem.Allocator,
    c: *const glm.Config,
    w: *const Weights,
    ids: []const u32,
    caches: []*Cache,
    starts: []const u32,
    ex: anytype,
    rt: Routes,
    want: Want,
) !Out {
    const b_usize = ids.len;
    std.debug.assert(b_usize >= 2 and b_usize <= max_batch_slots);
    std.debug.assert(caches.len == b_usize and starts.len == b_usize);
    const rows: u32 = @intCast(b_usize);
    const n: c_int = @intCast(rows);

    // Always force row-exact projections across multi-slot batches so every slot's outputs match 1-row serial bits
    // on both GPU (vqmv / vqmv3d) and CPU/8-bit (perRow).
    const local_re: rowexact.RowExact = .{};
    const re: *const rowexact.RowExact = rt.row_exact orelse &local_re;
    graph.setRowExact(re);
    defer graph.setRowExact(null);

    const m0 = g.mark();
    defer g.resetTo(m0);
    var h = g.keep(try graph.embed(g, w, ids));
    defer g.release(h);

    var slot_topk: [max_batch_slots]?T = @splat(null);
    defer for (slot_topk[0..b_usize]) |t| if (t) |arr| g.release(arr);

    const bl = graph.BufferLimits.set(rt);
    defer bl.restore();
    var since_commit: u32 = 0;
    const stride: u32 = @max(rt.commit_stride, 1);

    var captures: [graph.max_captures]?T = @splat(null);
    var cap_i: usize = 0;
    errdefer for (captures[0..cap_i]) |cap_opt| if (cap_opt) |cap_x| g.release(cap_x);
    std.debug.assert(want.capture_layers.len <= graph.max_captures);

    for (w.layers, 0..) |*lw, li| {
        const l: u32 = @intCast(li);
        const m = g.mark();
        const x = try graph.rmsNorm(g, h, lw.input_norm, c.rms_norm_eps);
        const h1 = try attentionBatchedSlots(g, c, lw, l, x, caches, starts, &slot_topk, re, rt, h);
        const x2 = try graph.rmsNorm(g, h1, lw.post_norm, c.rms_norm_eps);
        var added_h1 = false;
        const f = if (lw.dense) |d| blk: {
            added_h1 = true;
            break :blk try graph.mlpAdd(g, d, x2, h1);
        } else blk: {
            const mr = try graph.moeRows(g, c, lw, x2, rows, ex, rt, h1);
            added_h1 = mr.added_res;
            break :blk mr.y;
        };
        const next_h = g.keep(if (added_h1) f else try g.add(h1, f));
        if (cap_i < want.capture_layers.len and want.capture_layers[cap_i] == l) {
            captures[cap_i] = g.keep(next_h);
            cap_i += 1;
        }
        since_commit += 1;
        if (li == 0 or since_commit >= stride) {
            try g.asyncEval(&.{next_h});
            since_commit = 0;
        }
        g.release(h);
        h = next_h;
        g.resetTo(m);
    }
    for (caches) |ca| ca.commit(1);
    const normed = try graph.rmsNorm(g, h, w.norm, c.rms_norm_eps);
    const lg = try graph.qlinear(g, normed, w.lm_head);
    _ = a;
    _ = n;
    return .{
        .logits = g.keep(lg),
        .hidden = if (want.hidden) g.keep(normed) else null,
        .captures = captures,
        .n_captures = cap_i,
    };
}

fn attentionBatchedSlots(
    g: *G,
    c: *const glm.Config,
    lw: *const Layer,
    l: u32,
    x: T,
    caches: []*Cache,
    starts: []const u32,
    slot_topk: *[max_batch_slots]?T,
    re: *const rowexact.RowExact,
    rt: Routes,
    res_h: T,
) !T {
    const b_usize = caches.len;
    const rows: u32 = @intCast(b_usize);
    const n: c_int = @intCast(rows);
    const heads: c_int = @intCast(c.n_heads);
    const qhd: c_int = @intCast(c.qHeadDim());
    const nope: c_int = @intCast(c.qk_nope_head_dim);
    const rd: u32 = c.qk_rope_head_dim;
    const rp: c_int = @intCast(rd);
    const kvr: c_int = @intCast(c.kv_lora_rank);
    const ih: c_int = @intCast(c.index_n_heads);
    const ihd: c_int = @intCast(c.index_head_dim);

    // 1. Batched input projections: q_a, kv_a(lat, pe), and on full layers wk + weights_proj.
    var qr: T = undefined;
    var latent_all: T = undefined;
    var pe_all: T = undefined;
    var ik_normed: ?T = null;
    var wp_pre: ?T = null;
    var q_nope: T = undefined;
    var q_nope_rm: bool = false;
    var q_pe_hm: T = undefined;
    var iq_hm: ?T = null;

    const fused_in = try re.projectIn(
        g,
        x,
        lw.q_a,
        lw.kv_a,
        if (lw.indexer) |ix| ix.wk else null,
        if (lw.indexer) |ix| ix.weights_proj else null,
        c.kv_lora_rank,
        c.qk_rope_head_dim,
    );
    if (fused_in) |fi| {
        qr = try graph.rmsNorm(g, fi.qa, lw.q_a_norm, glm.latent_norm_eps);
        latent_all = try graph.rmsNorm(g, fi.lat, lw.kv_a_norm, glm.latent_norm_eps);
        pe_all = fi.pe;
        if (lw.indexer) |ix| {
            ik_normed = try graph.layerNorm(g, fi.wk.?, ix.k_norm_w, ix.k_norm_b, glm.index_norm_eps);
            wp_pre = fi.wp;
        }
    } else {
        qr = try graph.rmsNorm(g, try graph.qlinear(g, x, lw.q_a), lw.q_a_norm, glm.latent_norm_eps);
        const ckv = try graph.qlinear(g, x, lw.kv_a);
        latent_all = try graph.rmsNorm(g, try graph.lastSlice(g, ckv, 0, kvr), lw.kv_a_norm, glm.latent_norm_eps);
        pe_all = try g.reshape(try graph.lastSlice(g, ckv, kvr, kvr + rp), &.{ 1, 1, n, rp });
        if (lw.indexer) |ix| {
            ik_normed = try graph.layerNorm(g, try graph.ixLinear(g, x, ix.wk), ix.k_norm_w, ix.k_norm_b, glm.index_norm_eps);
        }
    }

    // 2. Batched q_b (+ wq_b on full layers).
    const fused_qb = try re.projectQb(
        g,
        qr,
        lw.q_b,
        if (lw.indexer) |ix| ix.wq_b else null,
        c.n_heads,
        c.qk_nope_head_dim,
        c.qk_rope_head_dim,
        c.index_n_heads,
        c.index_head_dim,
    );
    if (fused_qb) |fq| {
        q_nope = fq.q_nope_rm;
        q_nope_rm = true;
        q_pe_hm = fq.q_pe_hm;
        iq_hm = fq.iq_hm;
    } else {
        const qb = try g.transposeAxes(try g.reshape(try graph.qlinear(g, qr, lw.q_b), &.{ 1, n, heads, qhd }), &.{ 0, 2, 1, 3 });
        q_nope = try graph.lastSlice(g, qb, 0, nope);
        q_nope_rm = false;
        q_pe_hm = try graph.lastSlice(g, qb, nope, qhd);
        if (lw.indexer) |ix| {
            iq_hm = try g.transposeAxes(try g.reshape(try graph.ixLinear(g, qr, ix.wq_b), &.{ 1, n, ih, ihd }), &.{ 0, 2, 1, 3 });
        }
    }

    // 3. Per-slot RoPE at starts[i] and per-slot KV append.
    var qpe_slot: [max_batch_slots]T = undefined;
    var iq_slot: [max_batch_slots]T = undefined;
    for (0..b_usize) |i| {
        const r: c_int = @intCast(i);
        const pos = starts[i];
        const lat_i = try g.reshape(try graph.rowSlice(g, latent_all, r, r + 1), &.{ 1, 1, kvr });
        const kpe_i = try g.reshape(try graph.rope(g, try graph.rowSlice(g, pe_all, r, r + 1), rd, c.rope_theta, pos), &.{ 1, 1, rp });
        var ik_i: ?T = null;
        if (ik_normed) |ikn| {
            const ik_row = try g.reshape(try graph.rowSlice(g, ikn, r, r + 1), &.{ 1, 1, 1, ihd });
            ik_i = try g.reshape(try graph.rope(g, ik_row, rd, c.rope_theta, pos), &.{ 1, 1, ihd });
        }
        try caches[i].append(g, l, lat_i, kpe_i, ik_i);
        qpe_slot[i] = try graph.rope(g, try graph.rowSlice(g, q_pe_hm, r, r + 1), rd, c.rope_theta, pos);
        if (iq_hm) |iq_all| {
            iq_slot[i] = try graph.rope(g, try graph.rowSlice(g, iq_all, r, r + 1), rd, c.rope_theta, pos);
        }
    }

    // 4. Per-slot DSA indexer selection on full layers (shared layers reuse `slot_topk`).
    if (lw.indexer) |ix| {
        try selectBatchedSlots(g, c, ix, x, wp_pre, iq_slot[0..b_usize], caches, starts, slot_topk, l, rt.topk);
    }

    // 5. Batched embed_q across all B slots (1 launch via vqmv3d when available).
    const re3d = rt.vqmv3d;
    const ql_3d = if (re3d) |r3|
        try r3.project3d(g, q_nope, lw.embed_q.w, lw.embed_q.s, lw.embed_q.b, lw.embed_q.bits, rows, c.n_heads, c.qk_nope_head_dim, c.kv_lora_rank, q_nope_rm, true)
    else
        null;
    const q_lat_rm: T = ql_3d orelse blk: {
        const qin = if (q_nope_rm)
            try g.reshape(q_nope, &.{ n, heads, 1, nope })
        else
            try g.transposeAxes(q_nope, &.{ 2, 1, 0, 3 });
        const tmp = try graph.qlinear(g, qin, lw.embed_q);
        break :blk try g.reshape(tmp, &.{ n, heads, kvr });
    };

    // 6. Per-slot sparse MLA attention against each slot's own KV cache.
    const can_nax_geom = trunk_kernels.registersAttn(c.n_heads, c.kv_lora_rank, c.qk_rope_head_dim) and g.dtypeOf(q_lat_rm) == .bfloat16;
    const kk: c_int = @intCast(c.index_topk);
    var o_parts: [max_batch_slots]T = undefined;
    for (0..b_usize) |i| {
        const r: c_int = @intCast(i);
        const kv_i = try caches[i].latentView(g, l);
        const pe_i = try caches[i].ropeView(g, l);
        const ql_i = try g.slice(q_lat_rm, &.{ r, 0, 0 }, &.{ r + 1, heads, kvr }, &.{ 1, 1, 1 });
        if (rt.exact_attn_nax != null and can_nax_geom and c.index_topk == 2048 and slot_topk[i] != null) {
            const idx_2d = try g.reshape(slot_topk[i].?, &.{ 1, kk });
            o_parts[i] = try graph.exactNaxAbsorbedLatent(g, c, rt.exact_attn_nax.?, ql_i, qpe_slot[i], kv_i, pe_i, 1, idx_2d);
        } else if (rt.fused_attn != null and can_nax_geom) {
            const idx_opt = if (slot_topk[i]) |t| try g.reshape(t, &.{ 1, kk }) else null;
            o_parts[i] = try graph.naxAbsorbedLatent(g, c, rt.fused_attn.?, ql_i, qpe_slot[i], kv_i, pe_i, starts[i], 1, idx_opt);
        } else {
            const ql_4d = try g.reshape(ql_i, &.{ 1, heads, 1, kvr });
            const o_4d = try graph.absorbedLatent(g, c, ql_4d, qpe_slot[i], kv_i, pe_i, slot_topk[i]);
            o_parts[i] = try g.reshape(o_4d, &.{ 1, heads, kvr });
        }
    }
    const o_lat_all = try g.concat(o_parts[0..b_usize], 0);

    // 7. Batched unembed_out + o_proj + residual add h across all B slots.
    const o_rm = if (re3d) |r3|
        try r3.project3d(g, o_lat_all, lw.unembed_out.w, lw.unembed_out.s, lw.unembed_out.b, lw.unembed_out.bits, rows, c.n_heads, c.kv_lora_rank, c.v_head_dim, true, true)
    else
        null;
    const o2: T = if (o_rm) |orm|
        try g.reshape(orm, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) })
    else blk: {
        const tmp = try graph.qlinear(g, try g.reshape(o_lat_all, &.{ n, heads, 1, kvr }), lw.unembed_out);
        break :blk try g.reshape(tmp, &.{ n, heads * @as(c_int, @intCast(c.v_head_dim)) });
    };
    return graph.qlinearAdd(g, o2, res_h, lw.o);
}

fn setSlotTopk(slot_topk: *[max_batch_slots]?T, g: *G, i: usize, v: ?T) void {
    if (slot_topk[i]) |old| g.release(old);
    slot_topk[i] = if (v) |x| g.keep(x) else null;
}

fn selectBatchedSlots(
    g: *G,
    c: *const glm.Config,
    ix: graph.Indexer,
    x: T,
    wp_pre: ?T,
    iq_slots: []const T,
    caches: []*Cache,
    starts: []const u32,
    slot_topk: *[max_batch_slots]?T,
    l: u32,
    tk: ?*const topk_mod.Kernels,
) !void {
    const b_usize = caches.len;
    const topk = c.index_topk;
    var any_over = false;
    for (0..b_usize) |i| {
        if (starts[i] + 1 > topk) any_over = true else setSlotTopk(slot_topk, g, i, null);
    }
    if (!any_over) return;

    const ih_f: f64 = @floatFromInt(c.index_n_heads);
    const ihd_f: f64 = @floatFromInt(c.index_head_dim);
    const wp_raw = wp_pre orelse try graph.ixLinear(g, x, ix.weights_proj);
    const wts = try g.mul(
        try g.astype(wp_raw, .float32),
        try g.scalar(std.math.pow(f64, ih_f, -0.5) * std.math.pow(f64, ihd_f, -0.5), .float32),
    );
    const kk: c_int = @intCast(topk);

    var held_idx: [max_batch_slots]usize = undefined;
    var held_s: [max_batch_slots]T = undefined;
    var n_held: usize = 0;
    defer for (held_s[0..n_held]) |s_arr| g.release(s_arr);

    for (0..b_usize) |i| {
        const nb = starts[i] + 1;
        if (nb <= topk) continue;
        const m = g.mark();
        defer g.resetTo(m);
        const r: c_int = @intCast(i);
        const wb = try g.slice(wts, &.{ r, 0 }, &.{ r + 1, @intCast(c.index_n_heads) }, &.{ 1, 1 });
        const ik_all = try caches[i].indexView(g, l);
        var s: T = undefined;
        if (tk != null and tk.?.idx_score) {
            const sc3 = try tk.?.scoreRows(g, iq_slots[i], wb, ik_all, starts[i]);
            s = try g.reshape(sc3, &.{ 1, 1, 1, @intCast(nb) });
        } else {
            const k32 = if (caches[i].keep_f32) try caches[i].indexF32View(g, l) else try g.astype(ik_all, .float32);
            const qb = try g.astype(iq_slots[i], .float32);
            s = try g.matmul(qb, try graph.swapLast(g, k32));
            if (tk != null and tk.?.head_sum) {
                s = try tk.?.headSum(g, s, wb);
            } else {
                s = try g.maximum(s, try g.scalar(0, .float32));
                const w4 = try g.reshape(try g.transposeAxes(wb, &.{ 1, 0 }), &.{ 1, @intCast(c.index_n_heads), 1, 1 });
                s = try g.sum(try g.mul(s, w4), 1, true);
            }
        }
        if (tk != null and tk.?.parallel and nb >= tk.?.parallel_from) {
            const ids = try g.reshape(try tk.?.selectRow(g, s, topk), &.{ 1, 1, 1, kk });
            setSlotTopk(slot_topk, g, i, ids);
        } else {
            held_idx[n_held] = i;
            held_s[n_held] = g.keep(s);
            n_held += 1;
        }
    }

    if (n_held > 0) {
        const m = g.mark();
        defer g.resetTo(m);
        if (tk) |ks| {
            // One GPU launch over all heterogeneous-length slots (`topkRows`).
            const ids = try ks.topkRows(g, held_s[0..n_held], topk);
            for (0..n_held) |j| {
                const jr: c_int = @intCast(j);
                const row_ids = try g.reshape(try g.slice(ids, &.{ jr, 0 }, &.{ jr + 1, kk }, &.{ 1, 1 }), &.{ 1, 1, 1, kk });
                setSlotTopk(slot_topk, g, held_idx[j], row_ids);
            }
        } else {
            for (0..n_held) |j| {
                const nb = g.shapeOf(held_s[j]).dim(-1);
                const row_ids = try graph.lastSlice(g, try g.argpartition(held_s[j], nb - kk, -1), nb - kk, nb);
                setSlotTopk(slot_topk, g, held_idx[j], row_ids);
            }
        }
    }
}

// ── unit test: 0 bit diffs vs serial 1-row forwardRows across heterogeneous offsets ──

const testing = std.testing;

test "glm batched slots: forwardBatchedSlots matches serial 1-row forwardRows bit-for-bit across heterogeneous offsets (below and above index_topk)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try G.init(a, s);
    defer g.deinit();

    // Small 2-layer dense trunk (full layer 0 + shared layer 1, index_topk=8) to test exact full+shared selection,
    // per-slot RoPE offsets, per-slot KV appends, and hidden/capture outputs.
    const cfg_json =
        \\{"model_type":"glm_moe_dsa","attention_bias":false,"eos_token_id":[1],"first_k_dense_replace":1,"hidden_act":"silu",
        \\"hidden_size":128,"index_head_dim":64,"index_n_heads":4,"index_topk":8,"indexer_rope_interleave":true,"intermediate_size":128,
        \\"kv_lora_rank":128,"max_position_embeddings":256,"moe_intermediate_size":64,"moe_layer_freq":1,"n_group":1,
        \\"n_routed_experts":16,"n_shared_experts":1,"norm_topk_prob":true,"num_attention_heads":4,"num_experts_per_tok":8,
        \\"num_hidden_layers":2,"num_key_value_heads":4,"q_lora_rank":64,"qk_nope_head_dim":64,"qk_rope_head_dim":64,
        \\"rms_norm_eps":1e-05,"rope_interleave":true,"rope_parameters":{"rope_theta":10000,"rope_type":"default"},
        \\"routed_scaling_factor":1.0,"scoring_func":"sigmoid","tie_word_embeddings":false,"topk_group":1,
        \\"topk_method":"noaux_tc","v_head_dim":64,"vocab_size":128,
        \\"indexer_types":["full","shared"],"mlp_layer_types":["dense","sparse"],"quantization":{"group_size":64,"bits":4}}
    ;
    var cfg = try glm.Config.parse(a, cfg_json, null, null);
    defer cfg.deinit(a);

    var prng = std.Random.DefaultPrng.init(0xba7c4);
    const rand = prng.random();
    const ops = @import("rt/streamed/ops.zig");
    const Helpers = struct {
        fn dense(gg: *G, r: std.Random, shape: []const c_int, sd: f32) !T {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const v = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(v);
            for (v) |*x| x.* = r.floatNorm(f32) * sd;
            return gg.astype(try gg.hostArray(std.mem.sliceAsBytes(v), shape, .float32), .bfloat16);
        }
        fn quant(gg: *G, r: std.Random, shape: []const c_int, sd: f32) !graph.QLinear {
            const parts = try ops.quantizeAffine(gg, try dense(gg, r, shape, sd), glm.group_size, 4);
            return .{ .w = parts[0], .s = parts[1], .b = parts[2], .bits = 4 };
        }
    };

    const layers = try a.alloc(Layer, 2);
    defer a.free(layers);
    for (layers, 0..) |*lw, l| {
        lw.* = .{
            .input_norm = try g.ones(&.{128}, .bfloat16),
            .post_norm = try g.ones(&.{128}, .bfloat16),
            .q_a = try Helpers.quant(&g, rand, &.{ 64, 128 }, 0.1),
            .q_a_norm = try g.ones(&.{64}, .bfloat16),
            .q_b = try Helpers.quant(&g, rand, &.{ 4 * 128, 64 }, 0.1),
            .kv_a = try Helpers.quant(&g, rand, &.{ 128 + 64, 128 }, 0.1),
            .kv_a_norm = try g.ones(&.{128}, .bfloat16),
            .embed_q = try Helpers.quant(&g, rand, &.{ 4, 128, 64 }, 0.1),
            .unembed_out = try Helpers.quant(&g, rand, &.{ 4, 64, 128 }, 0.05),
            .o = try Helpers.quant(&g, rand, &.{ 128, 4 * 64 }, 0.05),
            .dense = .{
                .gate = try Helpers.quant(&g, rand, &.{ 128, 128 }, 0.1),
                .up = try Helpers.quant(&g, rand, &.{ 128, 128 }, 0.1),
                .down = try Helpers.quant(&g, rand, &.{ 128, 128 }, 0.05),
            },
        };
        if (l == 0) lw.indexer = .{
            .wq_b = graph.QLinear.dense(try Helpers.dense(&g, rand, &.{ 4 * 64, 64 }, 0.1)),
            .wk = graph.QLinear.dense(try Helpers.dense(&g, rand, &.{ 64, 128 }, 0.1)),
            .k_norm_w = try g.ones(&.{64}, .bfloat16),
            .k_norm_b = try g.zeros(&.{64}, .bfloat16),
            .weights_proj = graph.QLinear.dense(try Helpers.dense(&g, rand, &.{ 4, 128 }, 0.1)),
        };
    }
    const w: Weights = .{
        .embed = try Helpers.quant(&g, rand, &.{ 128, 128 }, 0.2),
        .norm = try g.ones(&.{128}, .bfloat16),
        .lm_head = try Helpers.quant(&g, rand, &.{ 128, 128 }, 0.1),
        .layers = layers,
    };

    const NoEx = struct {
        pub fn dropStaged(_: *@This()) void {}
        pub fn prompting(_: *const @This()) bool {
            return false;
        }
        pub fn readAheadSeed(_: *@This(), _: u32, _: []const u16) !void {}
        pub fn stageMisses(_: *@This(), _: u32) !void {}
        pub fn call(_: *@This(), _: *G, _: u32, _: T, _: T, _: T, _: ?T, _: []const T) !T {
            unreachable;
        }
    };
    var no_ex: NoEx = .{};

    // 3 slots with heterogeneous prefixes: len 3 (below index_topk=8), len 11 (above topk), len 17 (above topk).
    const prompts = [_][]const u32{
        &.{ 5, 11, 23 },
        &.{ 2, 7, 13, 19, 29, 31, 37, 41, 43, 47, 53 },
        &.{ 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48, 51 },
    };
    const steps = [_][3]u32{
        .{ 60, 61, 62 },
        .{ 70, 71, 72 },
        .{ 80, 81, 82 },
    };

    var ref_caches: [3]Cache = undefined;
    var bat_caches: [3]Cache = undefined;
    for (0..3) |i| {
        ref_caches[i] = try Cache.init(a, &cfg, 64);
        bat_caches[i] = try Cache.init(a, &cfg, 64);
    }
    defer for (0..3) |i| {
        ref_caches[i].deinit(&g);
        bat_caches[i].deinit(&g);
    };

    // Prefill both sets identically.
    for (0..3) |i| {
        const l1 = try graph.forward(&g, a, &cfg, &w, prompts[i], 0, &ref_caches[i], &no_ex, .{});
        const l2 = try graph.forward(&g, a, &cfg, &w, prompts[i], 0, &bat_caches[i], &no_ex, .{});
        try g.evalAll(&.{ l1, l2 });
        g.release(l1);
        g.release(l2);
    }

    // Run 3 batched decode steps across all 3 slots and assert 0 bit diffs against 1-row serial forwardRows!
    var cache_ptrs = [3]*Cache{ &bat_caches[0], &bat_caches[1], &bat_caches[2] };
    for (steps) |toks| {
        var starts: [3]u32 = undefined;
        for (0..3) |i| starts[i] = bat_caches[i].len;
        const bout = try forwardBatchedSlots(&g, a, &cfg, &w, &toks, &cache_ptrs, &starts, &no_ex, .{}, .{
            .hidden = true,
            .capture_layers = &.{ 0, 1 },
        });
        defer g.release(bout.logits);
        defer if (bout.hidden) |xh| g.release(xh);
        defer for (bout.captures[0..bout.n_captures]) |co| if (co) |arr| g.release(arr);
        try g.evalAll(&.{ bout.logits, bout.hidden.?, bout.captures[0].?, bout.captures[1].? });

        const b_lg = try g.hostBytes(bout.logits);
        const b_hd = try g.hostBytes(bout.hidden.?);
        const b_c1 = try g.hostBytes(bout.captures[1].?);

        for (0..3) |i| {
            const rout = try graph.forwardRows(&g, a, &cfg, &w, toks[i .. i + 1], ref_caches[i].len, &ref_caches[i], &no_ex, .{}, .{
                .hidden = true,
                .capture_layers = &.{ 0, 1 },
            });
            defer g.release(rout.logits);
            defer if (rout.hidden) |xh| g.release(xh);
            defer for (rout.captures[0..rout.n_captures]) |co| if (co) |arr| g.release(arr);
            try g.evalAll(&.{ rout.logits, rout.hidden.?, rout.captures[1].? });

            const r_lg = try g.hostBytes(rout.logits);
            const r_hd = try g.hostBytes(rout.hidden.?);
            const r_c1 = try g.hostBytes(rout.captures[1].?);

            try testing.expectEqualSlices(u8, r_lg, b_lg[i * 256 ..][0..256]);
            try testing.expectEqualSlices(u8, r_hd, b_hd[i * 256 ..][0..256]);
            try testing.expectEqualSlices(u8, r_c1, b_c1[i * 256 ..][0..256]);
            try testing.expectEqual(ref_caches[i].len, bat_caches[i].len);
        }
    }
}
