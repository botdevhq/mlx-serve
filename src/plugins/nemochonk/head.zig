//! NemoChonk MTP speculative head (`MistralLarge5MTP`) behind `SpecHooks.head`.
//! Pairs trunk final-normed hidden (`Forward.hidden_in`) with shifted tokens (`Forward.ids`):
//! `mtp_linear(cat[rmsNorm(embed(x), mtp_norm_e), rmsNorm(h, mtp_norm_h)])` through `mtp.n_layers`
//! single-residual DSA + MoE/Dense layers (supporting both Nano `shortcut_moe = true` and Flash
//! `shortcut_moe = false`), followed by `mtp_norm`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const trunk = @import("trunk.zig");
const fwd = @import("forward.zig");

const Array = mlx.mlx_array;
const Verdict = abi.Verdict;
const gpa = std.heap.c_allocator;

fn load(mp: *anyopaque, _: *const abi.LoadCtx) callconv(.c) Verdict {
    const m = trunk.of(mp);
    if (m.mtp == null) return Verdict.refuse(.unsupported, "nemochonk: the pack ships no MTP head");
    m.mtp_ready = true;
    return .ok;
}

fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m = trunk.of(mp);
    if (!m.mtp_ready or m.mtp == null) return Verdict.refuse(.failed, "nemochonk: MTP head not loaded");
    const h = &m.mtp.?;
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "nemochonk: MTP forward without cache_ops");
    if (f.caches.len != 1 or f.hidden_in.ctx == null or f.head != 0)
        return Verdict.refuse(.unsupported, "nemochonk: MTP expects one head, one cache, and trunk hidden");

    const normed = stepLast(m, h, ops, f) catch |e| return Verdict.named(.failed, @errorName(e));
    if (f.want_hidden) {
        out.hidden = .{ .ctx = normed.ctx };
    } else {
        _ = mlx.mlx_array_free(normed);
    }
    return .ok;
}

fn tokenIds(f: *const abi.Forward) !Array {
    if (f.ids.ctx != null) {
        var r = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&r, .{ .ctx = f.ids.ctx });
        return r;
    }
    const toks = f.tokens.slice();
    const buf = try gpa.alloc(i32, toks.len);
    defer gpa.free(buf);
    for (toks, buf) |t, *b| b.* = std.math.cast(i32, t) orelse return error.TokenOutOfRange;
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, @intCast(toks.len) }, 2, .int32);
}

/// Runs the full MTP block over all `S` rows and returns `[1, S, D]` final-normed hidden.
/// Exposed for parity tests; `stepLast` slices the final row for `SpecHooks.head`.
pub fn stepRows(
    m: *const trunk.Model,
    h: *const trunk.MtpHead,
    sl: fwd.Slots,
    ids: Array, // [1, S]
    hidden_in: Array, // [1, S, D]
) !Array {
    const s = m.s;
    const c = m.c;
    const emb = try m.embedding(ids); // [1, S, D]
    defer _ = mlx.mlx_array_free(emb);
    const esh = mlx.getShape(emb);
    const seq = esh[1];
    const d = esh[2];
    const dt = mlx.mlx_array_dtype(emb);

    var emb2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(emb2);
    try mlx.check(mlx.mlx_reshape(&emb2, emb, &[_]c_int{ seq, d }, 2, s));
    const en = try m.rmsNorm(emb2, h.norm_e);
    defer _ = mlx.mlx_array_free(en);

    var hid_cast = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hid_cast);
    try mlx.check(mlx.mlx_astype(&hid_cast, hidden_in, dt, s));
    var hid2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hid2);
    try mlx.check(mlx.mlx_reshape(&hid2, hid_cast, &[_]c_int{ seq, d }, 2, s));
    const hn = try m.rmsNorm(hid2, h.norm_h);
    defer _ = mlx.mlx_array_free(hn);

    var cat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cat);
    {
        const vec = mlx.mlx_vector_array_new_data(&[_]Array{ en, hn }, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&cat, vec, -1, s));
    }

    var x = try m.mm(&h.linear, cat); // [seq, D]
    defer _ = mlx.mlx_array_free(x);

    const ds = fwd.mtpDsaParams(c);
    for (h.layers, 0..) |*ml, li| {
        const a_in = try m.rmsNorm(x, ml.attn_norm);
        defer _ = mlx.mlx_array_free(a_in);
        const att = try fwd.dsaAttn(m, sl, 0, a_in, &ml.dsa, @intCast(li), ds);
        defer _ = mlx.mlx_array_free(att);

        var residual = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(residual);
        try mlx.check(mlx.mlx_add(&residual, x, att, s));

        const ffn_in = try m.rmsNorm(residual, ml.ffn_norm);
        defer _ = mlx.mlx_array_free(ffn_in);

        const ffn_out = switch (ml.ffn) {
            .dense => |*df| try fwd.denseFfn(m, df, ffn_in),
            .moe => |*moe| blk: {
                var sc_owned: Array = .{};
                defer if (sc_owned.ctx != null) {
                    _ = mlx.mlx_array_free(sc_owned);
                };
                const shortcut = if (c.mtp_shortcut_moe and moe.shortcut_norm.ctx != null) norm_blk: {
                    sc_owned = try m.rmsNorm(x, moe.shortcut_norm);
                    break :norm_blk sc_owned;
                } else ffn_in;

                const mo = try fwd.shortcutMoe(m, moe, shortcut, ffn_in);
                if (mo.shared.ctx == null) break :blk mo.routed;
                defer _ = mlx.mlx_array_free(mo.routed);
                defer _ = mlx.mlx_array_free(mo.shared);
                var sum = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sum);
                try mlx.check(mlx.mlx_add(&sum, mo.routed, mo.shared, s));
                break :blk sum;
            },
        };
        defer _ = mlx.mlx_array_free(ffn_out);

        var next_x = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_add(&next_x, residual, ffn_out, s));
        _ = mlx.mlx_array_free(x);
        x = next_x;
    }

    const normed2 = try m.rmsNorm(x, h.norm);
    defer _ = mlx.mlx_array_free(normed2);
    var out3 = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out3);
    try mlx.check(mlx.mlx_reshape(&out3, normed2, &[_]c_int{ 1, seq, d }, 3, s));
    return out3;
}

fn stepLast(m: *const trunk.Model, h: *const trunk.MtpHead, ops: *const abi.CacheOps, f: *const abi.Forward) !Array {
    const s = m.s;
    const ids = try tokenIds(f);
    defer _ = mlx.mlx_array_free(ids);
    const pos = [_]u32{@intCast(ops.len(f.caches.slice()[0], 0))};
    const sl: fwd.Slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = &pos };

    const all = try stepRows(m, h, sl, ids, .{ .ctx = f.hidden_in.ctx });
    const sh = mlx.getShape(all);
    if (sh[1] == 1) return all;
    defer _ = mlx.mlx_array_free(all);
    var last = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(last);
    try mlx.check(mlx.mlx_slice(&last, all, &[_]c_int{ 0, sh[1] - 1, 0 }, 3, &[_]c_int{ 1, sh[1], sh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    return last;
}

fn noop(_: *anyopaque, _: u32) callconv(.c) Verdict {
    return .ok;
}
fn release(_: *anyopaque, _: u32) callconv(.c) void {}
fn truncate(_: *anyopaque, _: u32, _: u64) callconv(.c) void {}
fn adopt(_: *anyopaque, _: u32, _: abi.Handle) callconv(.c) Verdict {
    return .ok;
}
fn select(_: *anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "nemochonk: the engine selects drafts");
}
fn bill(_: *const abi.Parsed) callconv(.c) u64 {
    return 0;
}

pub const hooks: abi.HeadHooks = .{
    .load = &load,
    .activate = &noop,
    .release = &release,
    .forward = &forward,
    .truncate = &truncate,
    .adopt = &adopt,
    .mark = &release,
    .draft_select = &select,
    .bill = &bill,
};
