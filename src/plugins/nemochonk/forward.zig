//! NemoChonk forward pass behind the model table: 3-stream wide residual trunk with Rank-3 Householder GDP
//! linear attention, NoPE DSA sparse MQA, dense clamped-ReLU^2 FFN, and Latent Shortcut MoE.
//! Supports prefill, decode, verify (with per-row GDP state capture), and batched rows.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const gatherExpertMm = @import("../../sdk/blocks/moe/experts.zig").gatherExpertMm;
const gather_qmm_nax = @import("../../sdk/blocks/moe/gather_qmm_nax.zig");
const verifyQmmNaxAvailable = @import("../../sdk/blocks/linear/verify_qmm_nax.zig").verifyQmmNaxAvailable;
const splice = @import("../../sdk/vision/splice.zig");
const config = @import("config.zig");
const trunk = @import("trunk.zig");
const kernels = @import("kernels.zig");
const prefill_kernels = @import("prefill_kernels.zig");
const bg4_v3 = @import("bg4_v3.zig");

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;
const Model = trunk.Model;
const gpa = std.heap.c_allocator;

pub const BATCH_MAX: usize = 8;

fn mx(a: abi.Array) Array {
    return .{ .ctx = a.ctx };
}

fn ab(a: Array) abi.Array {
    return .{ .ctx = a.ctx };
}

fn ok(v: abi.Verdict) !void {
    if (!v.isOk()) return error.CacheOpFailed;
}

pub const KvView = struct {
    raw: abi.KvView,
    ops: *const abi.CacheOps,
    k: Array,
    v: Array,

    pub fn deinit(self: *KvView) void {
        self.ops.release(&self.raw);
    }
};

pub const Slots = struct {
    ops: *const abi.CacheOps,
    caches: []const abi.Handle,
    positions: []const u32,

    pub fn len(self: Slots) usize {
        return self.caches.len;
    }

    pub fn append(self: Slots, i: usize, layer: u32, k: Array, v: Array, s: Stream) !KvView {
        var raw: abi.KvView = .{};
        try ok(self.ops.append(self.caches[i], layer, ab(k), ab(v), 0, .{ .ctx = s.ctx }, &raw));
        return .{ .raw = raw, .ops = self.ops, .k = mx(raw.k), .v = mx(raw.v) };
    }

    pub fn state(self: Slots, i: usize, layer: u32, which: abi.StateSlot) Array {
        return mx(self.ops.state(self.caches[i], layer, which));
    }

    pub fn setState(self: Slots, i: usize, layer: u32, which: abi.StateSlot, value: Array) !void {
        try ok(self.ops.set_state(self.caches[i], layer, which, ab(value)));
    }

    pub fn stateRows(self: Slots, layer: u32, which: abi.StateSlot, s: Stream) Array {
        return mx(self.ops.state_rows(self.caches.ptr, @intCast(self.caches.len), layer, which, .{ .ctx = s.ctx }));
    }

    pub fn setStateRows(self: Slots, layer: u32, which: abi.StateSlot, value: Array, s: Stream) !void {
        try ok(self.ops.set_state_rows(self.caches.ptr, @intCast(self.caches.len), layer, which, ab(value), .{ .ctx = s.ctx }));
    }

    pub fn evalWith(self: Slots, h: Array, layers: u32) !void {
        const vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(vec);
        _ = mlx.mlx_vector_array_append_value(vec, h);
        for (0..self.caches.len) |i| for (0..layers) |li| {
            const c = self.state(i, @intCast(li), .conv);
            if (c.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, c);
            const st = self.state(i, @intCast(li), .ssm);
            if (st.ctx != null) _ = mlx.mlx_vector_array_append_value(vec, st);
        };
        try mlx.check(mlx.mlx_eval(vec));
    }
};

pub const Step = struct {
    slots: Slots,
    batched: bool = false,
    capture: bool = false,
    eval_every: u32 = 0,
    media: abi.Array = .{},
    media_offset: u32 = 0,
};

pub const DsaParams = struct {
    topk: u32,
    index_heads: u32,
    index_head_dim: u32,
    norm_eps: f32,
    fp8_indexer: bool,
    fp8_kv_cache: bool,
    kv_scale_floor: f32 = 0.0,
    q_amax_floor: f32 = 0.0,
    k_amax_floor: f32 = 0.0,
    is_sparse: bool = true,
};

pub fn trunkDsaParams(c: *const config.Config, is_sparse: bool) DsaParams {
    return .{
        .topk = c.dsa_topk,
        .index_heads = c.dsa_index_heads,
        .index_head_dim = c.dsa_index_head_dim,
        .norm_eps = c.dsa_norm_eps,
        .fp8_indexer = c.dsa_fp8_indexer,
        .fp8_kv_cache = c.dsa_fp8_kv_cache,
        .kv_scale_floor = c.dsa_fp8_kv_cache_scale_floor,
        .q_amax_floor = c.dsa_fp8_indexer_q_amax_floor,
        .k_amax_floor = c.dsa_fp8_indexer_k_amax_floor,
        .is_sparse = is_sparse,
    };
}

pub fn mtpDsaParams(c: *const config.Config) DsaParams {
    return .{
        .topk = c.mtp_dsa_topk,
        .index_heads = c.mtp_dsa_index_heads,
        .index_head_dim = c.mtp_dsa_index_head_dim,
        .norm_eps = c.mtp_dsa_norm_eps,
        .fp8_indexer = c.mtp_dsa_fp8_indexer,
        .fp8_kv_cache = c.mtp_dsa_fp8_kv_cache,
        .is_sparse = true,
    };
}

const PendingWrite = struct {
    active: bool = false,
    update: Array = .{},
    extra: Array = .{},
    conn: trunk.WideConn = undefined,

    fn deinit(self: *PendingWrite) void {
        if (self.update.ctx != null) _ = mlx.mlx_array_free(self.update);
        if (self.extra.ctx != null) _ = mlx.mlx_array_free(self.extra);
        self.update = .{};
        self.extra = .{};
        self.active = false;
    }
};

/// Final-normed hidden `[1, S, D]`; the caller projects through `lmHead`.
pub fn hidden(m: *const Model, st: *const Step, token_ids: Array) !Array {
    const c = m.c;
    const s = m.s;

    var emb = try m.embedding(token_ids);
    defer _ = mlx.mlx_array_free(emb);
    if (st.media.ctx != null) {
        const img_id: u32 = if (c.vision.present) c.vision.image_token_id else if (c.image_token_id != 0) c.image_token_id else c.vision.image_token_id;
        if (img_id == 0) return error.InvalidMediaToken;
        // Splice visual embeddings onto ONLY image_token_id (10) right after embedding and before 3-stream
        // wide-residual replication, preserving [IMG_BREAK] (12) and [IMG_END] (13) as text embeddings.
        const raw_media = mx(st.media);
        if (mlx.mlx_array_ndim(raw_media) == 2) {
            const msh = mlx.getShape(raw_media);
            var m3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(m3);
            try mlx.check(mlx.mlx_reshape(&m3, raw_media, &[_]c_int{ 1, msh[0], msh[1] }, 3, s));
            emb = try splice.spliceRows(emb, token_ids, m3, &.{img_id}, st.media_offset, s);
        } else {
            emb = try splice.spliceRows(emb, token_ids, raw_media, &.{img_id}, st.media_offset, s);
        }
    }
    const esh = mlx.getShape(emb); // [B, S, D]
    const batch = esh[0];
    const seq_len = esh[1];
    const d = esh[2];
    const rows = batch * seq_len;
    const n_streams: c_int = @intCast(c.num_residual_streams);
    const is_prefill = seq_len > 1 and !st.batched;

    // Initialize C streams by repeating the token embedding.
    var streams = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(streams);
    {
        var e3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e3);
        try mlx.check(mlx.mlx_reshape(&e3, emb, &[_]c_int{ rows, 1, d }, 3, s));
        var bc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bc);
        try mlx.check(mlx.mlx_broadcast_to(&bc, e3, &[_]c_int{ rows, n_streams, d }, 3, s));
        try mlx.check(mlx.mlx_contiguous(&streams, bc, false, s));
    }

    var pending: PendingWrite = .{};
    defer pending.deinit();

    for (m.blocks, 0..) |*blk, bi| {
        const has_moe = blk.ffn == .moe;

        // Flush previous pending write + read attention input (and MoE shortcut if colocated).
        var pre = try kernels.wideResidualStep(s, .{
            .streams = streams,
            .update = if (pending.active) pending.update else null,
            .extra_update = if (pending.active and pending.extra.ctx != null) pending.extra else null,
            .write_logit = if (pending.active) pending.conn.write_logit else null,
            .ret_logit = if (pending.active) pending.conn.ret_logit else null,
            .max_forget = c.wide_residual_max_forget,
            .read_logit1 = blk.attn_conn.read_logit,
            .norm_w1 = blk.attn_norm,
            .eps1 = c.rms_norm_eps,
            .read_logit2 = if (has_moe) blk.ffn.moe.shortcut_reader else null,
            .norm_w2 = if (has_moe) blk.ffn.moe.shortcut_norm else null,
            .eps2 = c.rms_norm_eps,
        });
        pending.deinit();
        if (pre.streams.ctx != null) {
            _ = mlx.mlx_array_free(streams);
            streams = pre.streams;
            pre.streams = .{};
        }
        defer _ = mlx.mlx_array_free(pre.out1);
        defer if (pre.out2.ctx != null) {
            _ = mlx.mlx_array_free(pre.out2);
        };

        // Run mixer (GDP linear attention or DSA sparse MQA).
        const mixer_out = switch (blk.mixer) {
            .gdp => |*g| try gdpMixer(m, st, pre.out1, g, @intCast(bi)),
            .dsa => |*ds| try dsaMixer(m, st, pre.out1, ds, @intCast(bi), trunkDsaParams(c, blk.spec.is_sparse)),
        };

        if (blk.spec.ffn == .none) {
            pending = .{ .active = true, .update = mixer_out, .conn = blk.attn_conn };
        } else {
            defer _ = mlx.mlx_array_free(mixer_out);
            const fconn = blk.ffn_conn.?;

            // Write mixer_out to streams + read FFN input in one fused kernel.
            const mid = try kernels.wideResidualStep(s, .{
                .streams = streams,
                .update = mixer_out,
                .write_logit = blk.attn_conn.write_logit,
                .ret_logit = blk.attn_conn.ret_logit,
                .max_forget = c.wide_residual_max_forget,
                .read_logit1 = fconn.read_logit,
                .norm_w1 = blk.ffn_norm,
                .eps1 = c.rms_norm_eps,
            });
            _ = mlx.mlx_array_free(streams);
            streams = mid.streams;
            defer _ = mlx.mlx_array_free(mid.out1);

            switch (blk.ffn) {
                .none => unreachable,
                .dense => |*df| {
                    const y = try denseFfn(m, df, mid.out1);
                    pending = .{ .active = true, .update = y, .conn = fconn };
                },
                .moe => |*moe| {
                    const y = try shortcutMoe(m, moe, pre.out2, mid.out1);
                    pending = .{ .active = true, .update = y.routed, .extra = y.shared, .conn = fconn };
                },
            }
        }

        if (is_prefill and st.eval_every > 0 and ((bi + 1) % st.eval_every == 0 or bi + 1 == m.blocks.len)) {
            if (pending.active) {
                // Flush pending write before checkpoint eval so streams holds the full layer output.
                const flushed = try kernels.wideResidualStep(s, .{
                    .streams = streams,
                    .update = pending.update,
                    .extra_update = if (pending.extra.ctx != null) pending.extra else null,
                    .write_logit = pending.conn.write_logit,
                    .ret_logit = pending.conn.ret_logit,
                    .max_forget = c.wide_residual_max_forget,
                    .read_logit1 = m.readout_logit,
                    .norm_w1 = m.final_norm,
                    .eps1 = c.rms_norm_eps,
                });
                pending.deinit();
                _ = mlx.mlx_array_free(flushed.out1);
                _ = mlx.mlx_array_free(streams);
                streams = flushed.streams;
            }
            try st.slots.evalWith(streams, @intCast(bi + 1));
        }
    }

    // Final readout: flush last pending write + read through `wide_residual_readout` + `norm`.
    const final = try kernels.wideResidualStep(s, .{
        .streams = streams,
        .update = if (pending.active) pending.update else null,
        .extra_update = if (pending.active and pending.extra.ctx != null) pending.extra else null,
        .write_logit = if (pending.active) pending.conn.write_logit else null,
        .ret_logit = if (pending.active) pending.conn.ret_logit else null,
        .max_forget = c.wide_residual_max_forget,
        .read_logit1 = m.readout_logit,
        .norm_w1 = m.final_norm,
        .eps1 = c.rms_norm_eps,
    });
    pending.deinit();
    if (final.streams.ctx != null) _ = mlx.mlx_array_free(final.streams);
    defer _ = mlx.mlx_array_free(final.out1);

    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, final.out1, &[_]c_int{ batch, seq_len, d }, 3, s));
    return out;
}

// ── GDP Linear Attention ──

fn gdpMixer(m: *const Model, st: *const Step, x: Array, g: *const trunk.GdpLayer, layer: u32) !Array {
    const c = m.c;
    const s = m.s;
    const xsh = mlx.getShape(x); // [R, D]
    const rows = xsh[0];
    const dt = mlx.mlx_array_dtype(x);

    const n_h: c_int = @intCast(c.gdp_n_heads);
    const dk: c_int = @intCast(c.gdp_qk_head_dim);
    const dv: c_int = @intCast(c.gdp_v_head_dim);
    const nh: c_int = @intCast(c.gdp_num_householder);
    const k_conv: c_int = @intCast(c.gdp_conv_kernel_size);
    const q_dim = n_h * dk;
    const k_dim = q_dim * nh;
    const v_dim = n_h * nh * dv;
    const conv_dim = q_dim + k_dim + v_dim;
    const gate_dim = n_h * dv;
    const beta_dim = n_h * nh;

    var qkv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv);
    var gate_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_raw);
    var decay_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(decay_raw);
    var beta_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta_raw);

    if (g.w_in) |*w_in| {
        // Single fused input projection for [q, k, v, wo_gate, w_decay, w_beta].
        const all = try m.mm(w_in, x);
        defer _ = mlx.mlx_array_free(all);
        const o_gate = conv_dim;
        const o_dec = o_gate + gate_dim;
        const o_bet = o_dec + n_h;
        try mlx.check(mlx.mlx_slice(&qkv, all, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, conv_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&gate_raw, all, &[_]c_int{ 0, o_gate }, 2, &[_]c_int{ rows, o_dec }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&decay_raw, all, &[_]c_int{ 0, o_dec }, 2, &[_]c_int{ rows, o_bet }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&beta_raw, all, &[_]c_int{ 0, o_bet }, 2, &[_]c_int{ rows, o_bet + beta_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
    } else {
        const q_raw = try m.mm(&g.wq, x);
        defer _ = mlx.mlx_array_free(q_raw);
        const k_raw = try m.mm(&g.wk, x);
        defer _ = mlx.mlx_array_free(k_raw);
        const v_raw = try m.mm(&g.wv, x);
        defer _ = mlx.mlx_array_free(v_raw);
        gate_raw = try m.mm(&g.wo_gate, x);
        decay_raw = try m.mm(&g.w_decay, x);
        beta_raw = try m.mm(&g.w_beta, x);
        const vec = mlx.mlx_vector_array_new_data(&[_]Array{ q_raw, k_raw, v_raw }, 3);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&qkv, vec, -1, s));
    }

    var o_all = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o_all);

    if (!st.batched) {
        o_all = try gdpSlotRun(
            s,
            c,
            st.slots,
            0,
            layer,
            qkv,
            decay_raw,
            beta_raw,
            g.conv_w,
            g.a_log,
            g.dt_bias,
            rows,
            n_h,
            dk,
            dv,
            nh,
            k_conv,
            q_dim,
            k_dim,
            conv_dim,
            dt,
            st.capture,
        );
    } else {
        const n_slots = st.slots.len();
        const b_cnt: c_int = @intCast(n_slots);
        const conv_rows = st.slots.stateRows(layer, .conv, s);
        const ssm_rows = st.slots.stateRows(layer, .ssm, s);
        if (conv_rows.ctx != null and ssm_rows.ctx != null) {
            // Single-launch batched GDP conv + recurrence across all B=n_slots (cuts 2*(B-1) launches/layer).
            defer _ = mlx.mlx_array_free(conv_rows);
            defer _ = mlx.mlx_array_free(ssm_rows);
            var qkv_3d = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qkv_3d);
            try mlx.check(mlx.mlx_reshape(&qkv_3d, qkv, &[_]c_int{ b_cnt, 1, conv_dim }, 3, s));
            const conv_out = try kernels.gdpConvSilu(s, qkv_3d, conv_rows, g.conv_w);
            defer _ = mlx.mlx_array_free(conv_out.y);
            defer _ = mlx.mlx_array_free(conv_out.new_state);
            try st.slots.setStateRows(layer, .conv, conv_out.new_state, s);

            var q_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_sl);
            var k_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k_sl);
            var v_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_sl);
            try mlx.check(mlx.mlx_slice(&q_sl, conv_out.y, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ b_cnt, 1, q_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&k_sl, conv_out.y, &[_]c_int{ 0, 0, q_dim }, 3, &[_]c_int{ b_cnt, 1, q_dim + k_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&v_sl, conv_out.y, &[_]c_int{ 0, 0, q_dim + k_dim }, 3, &[_]c_int{ b_cnt, 1, conv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

            var q4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q4);
            var k5 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(k5);
            var v5 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v5);
            var dec3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(dec3);
            var bet4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(bet4);
            try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ b_cnt, 1, n_h, dk }, 4, s));
            try mlx.check(mlx.mlx_reshape(&k5, k_sl, &[_]c_int{ b_cnt, 1, n_h, nh, dk }, 5, s));
            try mlx.check(mlx.mlx_reshape(&v5, v_sl, &[_]c_int{ b_cnt, 1, n_h, nh, dv }, 5, s));
            try mlx.check(mlx.mlx_reshape(&dec3, decay_raw, &[_]c_int{ b_cnt, 1, n_h }, 3, s));
            try mlx.check(mlx.mlx_reshape(&bet4, beta_raw, &[_]c_int{ b_cnt, 1, n_h, nh }, 4, s));

            const rec = try kernels.gdpRecurrence(s, .{
                .q = q4,
                .k = k5,
                .v = v5,
                .decay = dec3,
                .beta_logits = bet4,
                .a_log = g.a_log,
                .dt_bias = g.dt_bias,
                .state_in = ssm_rows,
                .has_lower_bound = c.gdp_has_decay_lower_bound,
                .lower_bound = c.gdp_decay_lower_bound,
                .capture = false,
            });
            defer _ = mlx.mlx_array_free(rec.o);
            defer _ = mlx.mlx_array_free(rec.state);
            try st.slots.setStateRows(layer, .ssm, rec.state, s);
            try mlx.check(mlx.mlx_reshape(&o_all, rec.o, &[_]c_int{ b_cnt, n_h, dv }, 3, s));
        } else {
            if (conv_rows.ctx != null) _ = mlx.mlx_array_free(conv_rows);
            if (ssm_rows.ctx != null) _ = mlx.mlx_array_free(ssm_rows);
            const parts = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(parts);
            for (0..n_slots) |si| {
                const r0: c_int = @intCast(si);
                var qkv_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(qkv_i);
                var dec_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(dec_i);
                var bet_i = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(bet_i);
                try mlx.check(mlx.mlx_slice(&qkv_i, qkv, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, conv_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_slice(&dec_i, decay_raw, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, n_h }, 2, &[_]c_int{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_slice(&bet_i, beta_raw, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, n_h * nh }, 2, &[_]c_int{ 1, 1 }, 2, s));

                const oi = try gdpSlotRun(
                    s,
                    c,
                    st.slots,
                    si,
                    layer,
                    qkv_i,
                    dec_i,
                    bet_i,
                    g.conv_w,
                    g.a_log,
                    g.dt_bias,
                    1,
                    n_h,
                    dk,
                    dv,
                    nh,
                    k_conv,
                    q_dim,
                    k_dim,
                    conv_dim,
                    dt,
                    false,
                );
                defer _ = mlx.mlx_array_free(oi);
                _ = mlx.mlx_vector_array_append_value(parts, oi);
            }
            try mlx.check(mlx.mlx_concatenate_axis(&o_all, parts, 0, s));
        }
    }

    // Mamba2 gated group RMSNorm (`norm_before_gate = False`): norm(o * silu(gate)) * o_norm.
    var gate_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gate_3d);
    try mlx.check(mlx.mlx_reshape(&gate_3d, gate_raw, &[_]c_int{ rows, n_h, dv }, 3, s));
    const normed = try kernels.gdpMamba2Norm(s, o_all, gate_3d, g.o_norm, c.rms_norm_eps);
    defer _ = mlx.mlx_array_free(normed);
    return m.mm(&g.wo, normed);
}

fn gdpSlotRun(
    s: Stream,
    c: *const config.Config,
    sl: Slots,
    slot: usize,
    layer: u32,
    qkv_2d: Array, // [SEQ, conv_dim]
    decay_2d: Array, // [SEQ, H]
    beta_2d: Array, // [SEQ, H * NH]
    conv_w: Array,
    a_log: Array,
    dt_bias: Array,
    seq: c_int,
    n_h: c_int,
    dk: c_int,
    dv: c_int,
    nh: c_int,
    k_conv: c_int,
    q_dim: c_int,
    k_dim: c_int,
    conv_dim: c_int,
    dt: mlx.mlx_dtype,
    capture: bool,
) !Array {
    var qkv_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qkv_3d);
    try mlx.check(mlx.mlx_reshape(&qkv_3d, qkv_2d, &[_]c_int{ 1, seq, conv_dim }, 3, s));

    // Load or zero-init conv state [1, K-1, conv_dim].
    var conv_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_state);
    const existing_conv = sl.state(slot, layer, .conv);
    if (existing_conv.ctx != null) {
        _ = mlx.mlx_array_set(&conv_state, existing_conv);
    } else {
        try mlx.check(mlx.mlx_zeros(&conv_state, &[_]c_int{ 1, k_conv - 1, conv_dim }, 3, dt, s));
    }

    if (capture) {
        // Save [1, K-1 + SEQ, conv_dim] for speculative rollback.
        const cat_v = mlx.mlx_vector_array_new_data(&[_]Array{ conv_state, qkv_3d }, 2);
        defer _ = mlx.mlx_vector_array_free(cat_v);
        var conv_in = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_in);
        try mlx.check(mlx.mlx_concatenate_axis(&conv_in, cat_v, 1, s));
        try sl.setState(slot, layer, .conv_input, conv_in);
    }

    const conv_out = try kernels.gdpConvSilu(s, qkv_3d, conv_state, conv_w);
    defer _ = mlx.mlx_array_free(conv_out.y);
    defer _ = mlx.mlx_array_free(conv_out.new_state);
    try sl.setState(slot, layer, .conv, conv_out.new_state);

    // Slice q, k, v after conv+SiLU.
    var q_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_sl);
    var k_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_sl);
    var v_sl = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_sl);
    try mlx.check(mlx.mlx_slice(&q_sl, conv_out.y, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ 1, seq, q_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&k_sl, conv_out.y, &[_]c_int{ 0, 0, q_dim }, 3, &[_]c_int{ 1, seq, q_dim + k_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&v_sl, conv_out.y, &[_]c_int{ 0, 0, q_dim + k_dim }, 3, &[_]c_int{ 1, seq, conv_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    var q4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q4);
    var k5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k5);
    var v5 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v5);
    var dec3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dec3);
    var bet4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bet4);
    try mlx.check(mlx.mlx_reshape(&q4, q_sl, &[_]c_int{ 1, seq, n_h, dk }, 4, s));
    try mlx.check(mlx.mlx_reshape(&k5, k_sl, &[_]c_int{ 1, seq, n_h, nh, dk }, 5, s));
    try mlx.check(mlx.mlx_reshape(&v5, v_sl, &[_]c_int{ 1, seq, n_h, nh, dv }, 5, s));
    try mlx.check(mlx.mlx_reshape(&dec3, decay_2d, &[_]c_int{ 1, seq, n_h }, 3, s));
    try mlx.check(mlx.mlx_reshape(&bet4, beta_2d, &[_]c_int{ 1, seq, n_h, nh }, 4, s));

    // Load or zero-init f32 SSM state [1, H, DV, DK].
    var ssm_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ssm_state);
    const existing_ssm = sl.state(slot, layer, .ssm);
    if (existing_ssm.ctx != null) {
        _ = mlx.mlx_array_set(&ssm_state, existing_ssm);
    } else {
        try mlx.check(mlx.mlx_zeros(&ssm_state, &[_]c_int{ 1, n_h, dv, dk }, 4, .float32, s));
    }

    const rec = try kernels.gdpRecurrence(s, .{
        .q = q4,
        .k = k5,
        .v = v5,
        .decay = dec3,
        .beta_logits = bet4,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .state_in = ssm_state,
        .has_lower_bound = c.gdp_has_decay_lower_bound,
        .lower_bound = c.gdp_decay_lower_bound,
        .capture = capture,
    });
    defer _ = mlx.mlx_array_free(rec.o);
    defer _ = mlx.mlx_array_free(rec.state);
    defer if (rec.state_seq.ctx != null) {
        _ = mlx.mlx_array_free(rec.state_seq);
    };
    try sl.setState(slot, layer, .ssm, rec.state);

    if (capture and rec.state_seq.ctx != null) {
        // Engine rollback reads [SEQ, 1, H, DV, DK].
        var ss_rb = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ss_rb);
        try mlx.check(mlx.mlx_reshape(&ss_rb, rec.state_seq, &[_]c_int{ seq, 1, n_h, dv, dk }, 5, s));
        try sl.setState(slot, layer, .state_seq, ss_rb);
    }

    var o3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o3);
    try mlx.check(mlx.mlx_reshape(&o3, rec.o, &[_]c_int{ seq, n_h, dv }, 3, s));
    return o3;
}

// ── DSA Sparse MQA ──

fn dsaMixer(m: *const Model, st: *const Step, x: Array, d: *const trunk.DsaLayer, layer: u32, ds: DsaParams) !Array {
    return dsaRun(m, st.slots, 0, st.batched, x, d, layer, ds);
}

/// Runs one slot's DSA NoPE sparse MQA layer (shared by trunk DSA blocks and MTP DSA layers).
pub fn dsaAttn(
    m: *const Model,
    sl: Slots,
    slot: usize,
    x: Array, // [R, D]
    d: *const trunk.DsaLayer,
    layer: u32,
    ds: DsaParams,
) !Array {
    return dsaRun(m, sl, slot, false, x, d, layer, ds);
}

fn dsaRun(
    m: *const Model,
    sl: Slots,
    single_slot: usize,
    batched: bool,
    x: Array, // [R, D]
    d: *const trunk.DsaLayer,
    layer: u32,
    ds: DsaParams,
) !Array {
    const c = m.c;
    const s = m.s;
    const xsh = mlx.getShape(x);
    const rows = xsh[0];
    const h: c_int = @intCast(c.num_attention_heads);
    const hd: c_int = @intCast(c.head_dim);
    const q_dim = h * hd;
    const ih: c_int = @intCast(ds.index_heads);
    const ihd: c_int = @intCast(ds.index_head_dim);

    // Shared Q/K/V and indexer projections across all rows (single pass for batched decode and prefill).
    var q_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q_raw);
    var k = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    if (d.w_qkv) |*w_qkv| {
        const qkv = try m.mm(w_qkv, x);
        defer _ = mlx.mlx_array_free(qkv);
        try mlx.check(mlx.mlx_slice(&q_raw, qkv, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, q_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&k, qkv, &[_]c_int{ 0, q_dim }, 2, &[_]c_int{ rows, q_dim + hd }, 2, &[_]c_int{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&v, qkv, &[_]c_int{ 0, q_dim + hd }, 2, &[_]c_int{ rows, q_dim + 2 * hd }, 2, &[_]c_int{ 1, 1 }, 2, s));
    } else {
        q_raw = try m.mm(&d.wq, x);
        k = try m.mm(&d.wk, x);
        v = try m.mm(&d.wv, x);
    }

    if (ds.fp8_kv_cache) {
        const grp = @min(@as(c_int, 128), hd);
        const floor = ds.kv_scale_floor * 448.0;
        const kr = try kernels.fp8RoundGroup(s, k, grp, floor);
        _ = mlx.mlx_array_free(k);
        k = kr;
        const vr = try kernels.fp8RoundGroup(s, v, grp, floor);
        _ = mlx.mlx_array_free(v);
        v = vr;
    }

    var iq: Array = .{};
    defer if (iq.ctx != null) {
        _ = mlx.mlx_array_free(iq);
    };
    var iw: Array = .{};
    defer if (iw.ctx != null) {
        _ = mlx.mlx_array_free(iw);
    };
    var k_store = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_store);

    if (d.indexer) |*idx| {
        const qn = try m.layerNorm(x, idx.q_input_norm_w, idx.q_input_norm_b, ds.norm_eps);
        defer _ = mlx.mlx_array_free(qn);
        const iqb = try m.mm(&idx.wq_b, qn);
        defer _ = mlx.mlx_array_free(iqb);
        var iq3 = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(iq3);
        try mlx.check(mlx.mlx_reshape(&iq3, iqb, &[_]c_int{ rows, ih, ihd }, 3, s));

        var ik0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik0);
        var iw0 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iw0);
        if (idx.wk_wp) |*wk_wp| {
            const kw = try m.mm(wk_wp, x);
            defer _ = mlx.mlx_array_free(kw);
            try mlx.check(mlx.mlx_slice(&ik0, kw, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, ihd }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_slice(&iw0, kw, &[_]c_int{ 0, ihd }, 2, &[_]c_int{ rows, ihd + ih }, 2, &[_]c_int{ 1, 1 }, 2, s));
        } else {
            ik0 = try m.mm(&idx.wk, x);
            iw0 = try m.mm(&idx.weights_proj, x);
        }

        var ik = try m.layerNorm(ik0, idx.k_norm_w, idx.k_norm_b, ds.norm_eps);
        defer _ = mlx.mlx_array_free(ik);

        var iw_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iw_f);
        try mlx.check(mlx.mlx_astype(&iw_f, iw0, .float32, s));
        const iw_scale_val: f32 = 1.0 / (@sqrt(@as(f32, @floatFromInt(ds.index_head_dim))) * @sqrt(@as(f32, @floatFromInt(ds.index_heads))));
        const iw_sc = mlx.mlx_array_new_float(iw_scale_val);
        defer _ = mlx.mlx_array_free(iw_sc);
        iw = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&iw, iw_f, iw_sc, s));

        if (ds.fp8_indexer) {
            const iqr = try kernels.fp8RoundGroup(s, iq3, ihd, ds.q_amax_floor);
            _ = mlx.mlx_array_free(iq3);
            iq3 = iqr;
            const ikr = try kernels.fp8RoundGroup(s, ik, ihd, ds.k_amax_floor);
            _ = mlx.mlx_array_free(ik);
            ik = ikr;
        }
        iq = iq3;

        const kv_cat = mlx.mlx_vector_array_new_data(&[_]Array{ k, ik }, 2);
        defer _ = mlx.mlx_vector_array_free(kv_cat);
        try mlx.check(mlx.mlx_concatenate_axis(&k_store, kv_cat, -1, s));
    } else {
        _ = mlx.mlx_array_set(&k_store, k);
    }

    const k_stride = mlx.getShape(k_store)[1];
    const has_indexer = d.indexer != null;

    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    if (!batched) {
        flat = try dsaSlotAttn(s, c, sl, single_slot, layer, q_raw, k_store, v, iq, iw, has_indexer, rows, h, hd, k_stride, ds);
    } else {
        const n_slots = sl.len();
        const parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(parts);
        for (0..n_slots) |si| {
            const r0: c_int = @intCast(si);
            var qr_i = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qr_i);
            var ks_i = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ks_i);
            var v_i = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_i);
            try mlx.check(mlx.mlx_slice(&qr_i, q_raw, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, q_dim }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_slice(&ks_i, k_store, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, k_stride }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_slice(&v_i, v, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, hd }, 2, &[_]c_int{ 1, 1 }, 2, s));

            var iq_i: Array = .{};
            defer if (iq_i.ctx != null) {
                _ = mlx.mlx_array_free(iq_i);
            };
            var iw_i: Array = .{};
            defer if (iw_i.ctx != null) {
                _ = mlx.mlx_array_free(iw_i);
            };
            if (has_indexer) {
                iq_i = mlx.mlx_array_new();
                iw_i = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_slice(&iq_i, iq, &[_]c_int{ r0, 0, 0 }, 3, &[_]c_int{ r0 + 1, ih, ihd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
                try mlx.check(mlx.mlx_slice(&iw_i, iw, &[_]c_int{ r0, 0 }, 2, &[_]c_int{ r0 + 1, ih }, 2, &[_]c_int{ 1, 1 }, 2, s));
            }

            const yi = try dsaSlotAttn(s, c, sl, si, layer, qr_i, ks_i, v_i, iq_i, iw_i, has_indexer, 1, h, hd, k_stride, ds);
            defer _ = mlx.mlx_array_free(yi);
            _ = mlx.mlx_vector_array_append_value(parts, yi);
        }
        try mlx.check(mlx.mlx_concatenate_axis(&flat, parts, 0, s));
    }
    return m.mm(&d.wo, flat);
}

fn dsaSlotAttn(
    s: Stream,
    c: *const config.Config,
    sl: Slots,
    slot: usize,
    layer: u32,
    q_raw: Array, // [rows, H * HD]
    k_store: Array, // [rows, k_stride]
    v: Array, // [rows, HD]
    iq: Array, // [rows, ih, ihd] or null
    iw: Array, // [rows, ih] or null
    has_indexer: bool,
    rows: c_int,
    h: c_int,
    hd: c_int,
    k_stride: c_int,
    ds: DsaParams,
) !Array {
    const ih: c_int = @intCast(ds.index_heads);
    const ihd: c_int = @intCast(ds.index_head_dim);
    const topk: c_int = @intCast(ds.topk);

    var k4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k4);
    var v4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v4);
    try mlx.check(mlx.mlx_reshape(&k4, k_store, &[_]c_int{ 1, 1, rows, k_stride }, 4, s));
    try mlx.check(mlx.mlx_reshape(&v4, v, &[_]c_int{ 1, 1, rows, hd }, 4, s));

    var view = try sl.append(slot, layer, k4, v4, s);
    defer view.deinit();

    const vsh = mlx.getShape(view.k); // [1, 1, T, k_stride]
    const total_kv = vsh[2];
    const past = total_kv - rows;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)));

    // Dense causal fast path when every causal key fits inside topk (or attention is non-sparse).
    if (!ds.is_sparse or !has_indexer or total_kv <= topk) {
        var k_attn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_attn);
        if (k_stride == hd) {
            _ = mlx.mlx_array_set(&k_attn, view.k);
        } else {
            try mlx.check(mlx.mlx_slice(&k_attn, view.k, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ 1, 1, total_kv, hd }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        }
        var q4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q4);
        {
            var q_tmp = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q_tmp);
            try mlx.check(mlx.mlx_reshape(&q_tmp, q_raw, &[_]c_int{ 1, rows, h, hd }, 4, s));
            try mlx.check(mlx.mlx_transpose_axes(&q4, q_tmp, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        }
        var sdpa = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sdpa);
        const mask_mode: [*:0]const u8 = if (rows > 1) "causal" else "";
        try mlx.check(mlx.mlx_fast_scaled_dot_product_attention(&sdpa, q4, k_attn, view.v, attn_scale, mask_mode, .{ .ctx = null }, .{ .ctx = null }, false, s));
        var tr = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tr);
        try mlx.check(mlx.mlx_transpose_axes(&tr, sdpa, &[_]c_int{ 0, 2, 1, 3 }, 4, s));
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, tr, &[_]c_int{ rows, h * hd }, 2, s));
        return flat;
    }

    // Sparse top-k path: fused causal-skipping indexer scoring (sub-chunked on long contexts to bound RAM).
    var k_cache2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k_cache2);
    try mlx.check(mlx.mlx_reshape(&k_cache2, view.k, &[_]c_int{ total_kv, k_stride }, 2, s));
    var v_cache2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_cache2);
    try mlx.check(mlx.mlx_reshape(&v_cache2, view.v, &[_]c_int{ total_kv, hd }, 2, s));

    const score_elems: i64 = @as(i64, rows) * @as(i64, total_kv);
    // Cap neg_scores to <= 64 MiB (16M f32 elems) even at 256K-1M context lengths.
    const q_chunk: c_int = @max(@as(c_int, 16), @min(@as(c_int, 512), @divTrunc(@as(c_int, 16_000_000), @max(total_kv, 1))));
    var top_i = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_i);
    if (score_elems <= 16_000_000 or rows <= q_chunk) {
        top_i = try dsaSelectTopKChunk(s, iq, iw, k_cache2, hd, ih, ihd, rows, total_kv, past, topk);
    } else {
        const idx_parts = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(idx_parts);
        var q0: c_int = 0;
        while (q0 < rows) : (q0 += q_chunk) {
            const q1 = @min(rows, q0 + q_chunk);
            var iq_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(iq_sl);
            var iw_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(iw_sl);
            try mlx.check(mlx.mlx_slice(&iq_sl, iq, &[_]c_int{ q0, 0, 0 }, 3, &[_]c_int{ q1, ih, ihd }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&iw_sl, iw, &[_]c_int{ q0, 0 }, 2, &[_]c_int{ q1, ih }, 2, &[_]c_int{ 1, 1 }, 2, s));
            const part = try dsaSelectTopKChunk(s, iq_sl, iw_sl, k_cache2, hd, ih, ihd, q1 - q0, total_kv, past + q0, topk);
            defer _ = mlx.mlx_array_free(part);
            if (total_kv >= 65536) try mlx.check(mlx.mlx_array_eval(part));
            _ = mlx.mlx_vector_array_append_value(idx_parts, part);
        }
        try mlx.check(mlx.mlx_concatenate_axis(&top_i, idx_parts, 0, s));
    }

    var q3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q3);
    try mlx.check(mlx.mlx_reshape(&q3, q_raw, &[_]c_int{ rows, h, hd }, 3, s));

    const attn_out = try kernels.sparseMqaAttn(s, q3, k_cache2, v_cache2, top_i, attn_scale);
    defer _ = mlx.mlx_array_free(attn_out);
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    try mlx.check(mlx.mlx_reshape(&flat, attn_out, &[_]c_int{ rows, h * hd }, 2, s));
    return flat;
}

fn dsaSelectTopKChunk(
    s: Stream,
    iq: Array, // [q_len, ih, ihd]
    iw: Array, // [q_len, ih] f32
    k_cache2: Array, // [total_kv, k_stride]
    hd: c_int,
    ih: c_int,
    ihd: c_int,
    q_len: c_int,
    total_kv: c_int,
    past_q: c_int,
    topk: c_int,
) !Array {
    var neg_scores = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_scores);

    if (try prefill_kernels.dsaIndexerNegScores(s, iq, iw, k_cache2, hd, past_q)) |fused| {
        neg_scores = fused;
    } else {
        // Exact CPU/fallback scoring via MLX matmul.
        var ik_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_2d);
        try mlx.check(mlx.mlx_slice(&ik_2d, k_cache2, &[_]c_int{ 0, hd }, 2, &[_]c_int{ total_kv, hd + ihd }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ik_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_f);
        try mlx.check(mlx.mlx_astype(&ik_f, ik_2d, .float32, s));
        var ik_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_t);
        try mlx.check(mlx.mlx_transpose(&ik_t, ik_f, s));

        var iq_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iq_f);
        try mlx.check(mlx.mlx_astype(&iq_f, iq, .float32, s));
        var dots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dots);
        try mlx.check(mlx.mlx_matmul(&dots, iq_f, ik_t, s)); // [q_len, ih, total_kv]

        const zero_f = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zero_f);
        var relued = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(relued);
        try mlx.check(mlx.mlx_maximum(&relued, dots, zero_f, s));
        var iw3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iw3);
        try mlx.check(mlx.mlx_reshape(&iw3, iw, &[_]c_int{ q_len, ih, 1 }, 3, s));
        var weighted = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(weighted);
        try mlx.check(mlx.mlx_multiply(&weighted, relued, iw3, s));
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_sum_axis(&scores, weighted, 1, false, s)); // [q_len, total_kv]

        if (q_len > 1 or past_q + 1 < total_kv) {
            var cols = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cols);
            try mlx.check(mlx.mlx_arange(&cols, 0.0, @floatFromInt(total_kv), 1.0, .int32, s));
            var cols2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(cols2);
            try mlx.check(mlx.mlx_reshape(&cols2, cols, &[_]c_int{ 1, total_kv }, 2, s));

            var ridx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ridx);
            try mlx.check(mlx.mlx_arange(&ridx, @floatFromInt(past_q), @floatFromInt(past_q + q_len), 1.0, .int32, s));
            var ridx2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ridx2);
            try mlx.check(mlx.mlx_reshape(&ridx2, ridx, &[_]c_int{ q_len, 1 }, 2, s));

            var mask = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(mask);
            try mlx.check(mlx.mlx_greater(&mask, cols2, ridx2, s));
            const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
            defer _ = mlx.mlx_array_free(neg_inf);
            var masked = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_where(&masked, mask, neg_inf, scores, s));
            _ = mlx.mlx_array_free(scores);
            scores = masked;
        }
        try mlx.check(mlx.mlx_negative(&neg_scores, scores, s));
    }

    if (try prefill_kernels.dsaTopKSelect(s, neg_scores, past_q, topk)) |fast_top| {
        return fast_top;
    }

    var sorted_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sorted_u);
    if (total_kv <= 4096) {
        try mlx.check(mlx.mlx_argsort_axis(&sorted_u, neg_scores, -1, s));
    } else {
        try mlx.check(mlx.mlx_argpartition_axis(&sorted_u, neg_scores, topk - 1, -1, s));
    }
    var top_u = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(top_u);
    try mlx.check(mlx.mlx_slice(&top_u, sorted_u, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ q_len, topk }, 2, &[_]c_int{ 1, 1 }, 2, s));
    var top_i = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(top_i);
    try mlx.check(mlx.mlx_astype(&top_i, top_u, .int32, s));

    // When leading query rows have fewer than topk causal tokens, mark future slots -1.
    if (past_q + 1 < topk) {
        var ridx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ridx);
        try mlx.check(mlx.mlx_arange(&ridx, @floatFromInt(past_q), @floatFromInt(past_q + q_len), 1.0, .int32, s));
        var ridx2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ridx2);
        try mlx.check(mlx.mlx_reshape(&ridx2, ridx, &[_]c_int{ q_len, 1 }, 2, s));
        var valid = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(valid);
        try mlx.check(mlx.mlx_less_equal(&valid, top_i, ridx2, s));
        const neg1 = mlx.mlx_array_new_int(-1);
        defer _ = mlx.mlx_array_free(neg1);
        var clean = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_where(&clean, valid, top_i, neg1, s));
        _ = mlx.mlx_array_free(top_i);
        top_i = clean;
    }
    return top_i;
}

// ── Dense FFN & Latent Shortcut MoE ──

pub fn denseFfn(m: *const Model, df: *const trunk.DenseFfn, x: Array) !Array {
    const h = try m.mm(&df.w1, x);
    defer _ = mlx.mlx_array_free(h);
    const act = try kernels.clampedRelu2(m.s, h, m.c.clamp_scale, false);
    defer _ = mlx.mlx_array_free(act);
    return m.mm(&df.w2, act);
}

pub const MoeOut = struct {
    routed: Array,
    shared: Array = .{},
};

pub fn shortcutMoe(m: *const Model, moe: *const trunk.ShortcutMoe, shortcut: Array, shared_in: Array) !MoeOut {
    const c = m.c;
    const s = m.s;
    const sh = mlx.getShape(shortcut); // [R, D]
    const rows = sh[0];
    const dt = mlx.mlx_array_dtype(shortcut);
    const topk: c_int = @intCast(c.num_experts_per_tok);
    const latent_dim: c_int = @intCast(c.moe_latent_size);
    const inter_dim: c_int = @intCast(c.moe_intermediate_size);

    // 1. Exact FP32 sigmoid routing with score-space (Nano) or logit-space (Flash) bias.
    const logits = try kernels.lmHeadF32(s, shortcut, moe.gate_w); // [R, E] exact f32
    defer _ = mlx.mlx_array_free(logits);
    var inds: Array = .{};
    defer if (inds.ctx != null) {
        _ = mlx.mlx_array_free(inds);
    };
    var weights: Array = .{};
    defer if (weights.ctx != null) {
        _ = mlx.mlx_array_free(weights);
    };

    if (try prefill_kernels.moeRouterTopk(s, logits, moe.router_biases, topk, c.routed_scale, c.router_bias_space == .logit)) |fused| {
        inds = fused.inds;
        weights = fused.weights;
    } else {
        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_sigmoid(&scores, logits, s));

        var keys = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(keys);
        const base_keys = if (c.router_bias_space == .logit) logits else scores;
        if (moe.router_biases.ctx != null) {
            try mlx.check(mlx.mlx_add(&keys, base_keys, moe.router_biases, s));
        } else {
            _ = mlx.mlx_array_set(&keys, base_keys);
        }

        var neg_keys = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(neg_keys);
        try mlx.check(mlx.mlx_negative(&neg_keys, keys, s));
        var sorted_e = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted_e);
        try mlx.check(mlx.mlx_argsort_axis(&sorted_e, neg_keys, -1, s));
        inds = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&inds, sorted_e, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ rows, topk }, 2, &[_]c_int{ 1, 1 }, 2, s));

        var top_scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(top_scores);
        try mlx.check(mlx.mlx_take_along_axis(&top_scores, scores, inds, -1, s));
        var denom = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(denom);
        try mlx.check(mlx.mlx_sum_axis(&denom, top_scores, -1, true, s));
        var norm_w = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(norm_w);
        try mlx.check(mlx.mlx_divide(&norm_w, top_scores, denom, s));
        const rs = mlx.mlx_array_new_float(c.routed_scale);
        defer _ = mlx.mlx_array_free(rs);
        weights = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&weights, norm_w, rs, s)); // [R, K] f32
    }

    // 2. Down-project shortcut into expert latent space.
    const latent = try m.mm(&moe.down_proj, shortcut);
    defer _ = mlx.mlx_array_free(latent);

    // 3. Routed experts: BG4v3 2-tier trellis, fused Metal MXFP4 decode (R <= 16), or gatherExpertMm.
    var routed_latent: Array = .{};
    if (moe.bg4) |*bg| {
        routed_latent = try bg4_v3.forward(s, bg, latent, inds, weights, c.clamp_scale);
    } else {
        const w1 = &moe.experts_w1;
        const w2 = &moe.experts_w2;
        if (w1.s.ctx != null and w2.s.ctx != null and w1.mode == .mxfp4 and w2.mode == .mxfp4 and w1.group_size == 32 and w2.group_size == 32) {
            if (try kernels.moeMxfp4Decode(s, latent, w1.w, w1.s, w2.w, w2.s, inds, weights, c.clamp_scale)) |fast_y| {
                routed_latent = fast_y;
            }
        }
        if (routed_latent.ctx == null) {
            routed_latent = try routedExpertsGather(s, latent, w1, w2, inds, weights, rows, topk, latent_dim, inter_dim, c.clamp_scale, dt);
        }
    }
    defer _ = mlx.mlx_array_free(routed_latent);

    // 4. Expert latent RMSNorm + up-projection.
    const normed_lat = try m.rmsNorm(routed_latent, moe.latent_norm);
    defer _ = mlx.mlx_array_free(normed_lat);
    const routed = try m.mm(&moe.up_proj, normed_lat);
    errdefer _ = mlx.mlx_array_free(routed);

    // 5. Shared expert on post-mixer FFN input.
    var shared: Array = .{};
    if (moe.shared_w1.w.ctx != null) {
        const sh1 = try m.mm(&moe.shared_w1, shared_in);
        defer _ = mlx.mlx_array_free(sh1);
        const sh_act = try kernels.clampedRelu2(s, sh1, c.clamp_scale, false);
        defer _ = mlx.mlx_array_free(sh_act);
        shared = try m.mm(&moe.shared_w2, sh_act);
    }
    return .{ .routed = routed, .shared = shared };
}

fn routedExpertsGather(
    s: Stream,
    latent: Array, // [R, L]
    w1: *const trunk.ExpertStack,
    w2: *const trunk.ExpertStack,
    inds: Array, // [R, K]
    weights: Array, // [R, K] f32
    rows: c_int,
    topk: c_int,
    latent_dim: c_int,
    inter_dim: c_int,
    clamp_scale: f32,
    dt: mlx.mlx_dtype,
) !Array {
    const null_arr: Array = .{ .ctx = null };
    const total_pairs = rows * topk;
    var y_3d = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_3d);

    if (total_pairs >= 64 and w1.s.ctx != null and w2.s.ctx != null) {
        // Sorted expert dispatch engages NAX / sorted gather_qmm on wide prefill chunks.
        var flat_inds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat_inds);
        try mlx.check(mlx.mlx_reshape(&flat_inds, inds, &[_]c_int{total_pairs}, 1, s));
        var order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(order);
        try mlx.check(mlx.mlx_argsort_axis(&order, flat_inds, 0, s));
        var inv_order = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inv_order);
        try mlx.check(mlx.mlx_argsort_axis(&inv_order, order, 0, s));
        var sorted_rhs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sorted_rhs);
        try mlx.check(mlx.mlx_take_axis(&sorted_rhs, flat_inds, order, 0, s));

        const k_div = mlx.mlx_array_new_int(topk);
        defer _ = mlx.mlx_array_free(k_div);
        var tok_idx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(tok_idx);
        try mlx.check(mlx.mlx_floor_divide(&tok_idx, order, k_div, s));

        const nax_ok = verifyQmmNaxAvailable();
        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        var h1_done = false;
        if (nax_ok and w1.mode.isFp4()) {
            var lat3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(lat3);
            try mlx.check(mlx.mlx_reshape(&lat3, latent, &[_]c_int{ rows, 1, latent_dim }, 3, s));
            var rmap = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(rmap);
            try mlx.check(mlx.mlx_astype(&rmap, tok_idx, .uint32, s));
            if (try gather_qmm_nax.sortedGatherMappedPrompt(lat3, rmap, w1.w, w1.s, w1.b, sorted_rhs, w1.bits, w1.group_size, true, true, s)) |mapped| {
                _ = mlx.mlx_array_free(h1);
                h1 = mapped;
                h1_done = true;
            }
        }
        if (!h1_done) {
            var x_s = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_s);
            try mlx.check(mlx.mlx_take_axis(&x_s, latent, tok_idx, 0, s));
            var x_s3 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(x_s3);
            try mlx.check(mlx.mlx_reshape(&x_s3, x_s, &[_]c_int{ total_pairs, 1, latent_dim }, 3, s));
            try gatherExpertMm(&h1, x_s3, w1.w, w1.s, w1.b, null_arr, sorted_rhs, w1.bits, w1.group_size, w1.mode, true, s);
        }

        const h1_act = try kernels.clampedRelu2(s, h1, clamp_scale, true);
        defer _ = mlx.mlx_array_free(h1_act);
        var h1_3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1_3);
        try mlx.check(mlx.mlx_reshape(&h1_3, h1_act, &[_]c_int{ total_pairs, 1, inter_dim }, 3, s));
        var h2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h2);
        var h2_done = false;
        if (nax_ok and w2.mode.isFp4()) {
            if (try gather_qmm_nax.sortedGatherPrompt(h1_3, w2.w, w2.s, w2.b, sorted_rhs, w2.bits, w2.group_size, true, true, s)) |fast_h2| {
                _ = mlx.mlx_array_free(h2);
                h2 = fast_h2;
                h2_done = true;
            }
        }
        if (!h2_done) {
            try gatherExpertMm(&h2, h1_3, w2.w, w2.s, w2.b, null_arr, sorted_rhs, w2.bits, w2.group_size, w2.mode, true, s);
        }

        var h2_2d = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h2_2d);
        try mlx.check(mlx.mlx_reshape(&h2_2d, h2, &[_]c_int{ total_pairs, latent_dim }, 2, s));
        var uns = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(uns);
        try mlx.check(mlx.mlx_take_axis(&uns, h2_2d, inv_order, 0, s));
        try mlx.check(mlx.mlx_reshape(&y_3d, uns, &[_]c_int{ rows, topk, latent_dim }, 3, s));
    } else {
        var x4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x4);
        try mlx.check(mlx.mlx_reshape(&x4, latent, &[_]c_int{ rows, 1, 1, latent_dim }, 4, s));

        var h1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1);
        try gatherExpertMm(&h1, x4, w1.w, w1.s, w1.b, null_arr, inds, w1.bits, w1.group_size, w1.mode, false, s);
        const h1_act = try kernels.clampedRelu2(s, h1, clamp_scale, true);
        defer _ = mlx.mlx_array_free(h1_act);
        var h1_4 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h1_4);
        try mlx.check(mlx.mlx_reshape(&h1_4, h1_act, &[_]c_int{ rows, topk, 1, inter_dim }, 4, s));
        var h2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(h2);
        try gatherExpertMm(&h2, h1_4, w2.w, w2.s, w2.b, null_arr, inds, w2.bits, w2.group_size, w2.mode, false, s);
        try mlx.check(mlx.mlx_reshape(&y_3d, h2, &[_]c_int{ rows, topk, latent_dim }, 3, s));
    }

    // Score-weighted sum in float32, cast back to act_dtype.
    var yf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(yf);
    try mlx.check(mlx.mlx_astype(&yf, y_3d, .float32, s));
    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    try mlx.check(mlx.mlx_reshape(&w3, weights, &[_]c_int{ rows, topk, 1 }, 3, s));
    var prod = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(prod);
    try mlx.check(mlx.mlx_multiply(&prod, yf, w3, s));
    var summed = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(summed);
    try mlx.check(mlx.mlx_sum_axis(&summed, prod, 1, false, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, summed, dt, s));
    return out;
}
