//! Thread-safe handle registry connecting MLX sentinel `(w, sc)` array pairs to FITQ 1.0 descriptors.
//! `claims(w, sc)` is O(1) without GPU eval (checks `sc` dtype==.int64, shape==[2], magic==MAGIC_FITQ).
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const shared = @import("../../util/shared.zig");
const os_mutex = @import("../../util/os_mutex.zig");
const spec = @import("spec.zig");
const kernels = @import("kernels.zig");
const CodeType = spec.CodeType;

pub const MAGIC_FITQ: i64 = 0x4649_5451_3130_0001; // "FITQ10\x00\x01"

pub const PackedDense = struct {
    streams: mlx.mlx_array,
    s_row: mlx.mlx_array,
    unit_arr: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    ct: CodeType,
    N: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
    groups: usize = 1,
};

pub const Plain8Dense = struct {
    u8_w: mlx.mlx_array,
    s_row: mlx.mlx_array,
    sign_in: ?mlx.mlx_array,
    out_signs: ?mlx.mlx_array,
    N: c_int,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
};

pub const MoeBank = struct {
    streams: mlx.mlx_array,
    streams_view: mlx.mlx_array = .{ .ctx = null },
    s_row: mlx.mlx_array,
    out_signs: mlx.mlx_array,
    exp_meta: mlx.mlx_array,
    sign_in_shared: ?mlx.mlx_array,
    sign_in_per_expert: ?mlx.mlx_array,
    E: c_int,
    N: c_int,
    N_full: c_int = 0,
    row_off: c_int = 0,
    K: c_int,
    rot_in: usize,
    rot_out: usize,
};

pub const Entry = union(enum) {
    packed_dense: PackedDense,
    plain8_dense: Plain8Dense,
    moe_bank: MoeBank,
};

const RegistryState = struct {
    mu: os_mutex.Mutex = .{},
    entries: std.ArrayListUnmanaged(Entry) = .empty,
};

pub const state_shared = shared.Shared(RegistryState, "fitq_registry", .{}, @This());

inline fn state() *RegistryState {
    return state_shared.get();
}

fn retain(a: mlx.mlx_array) mlx.mlx_array {
    var out = mlx.mlx_array_new();
    _ = mlx.mlx_array_set(&out, a);
    return out;
}

fn retainOpt(opt: ?mlx.mlx_array) ?mlx.mlx_array {
    return if (opt) |a| retain(a) else null;
}

pub const Pair = struct {
    w: mlx.mlx_array,
    sc: mlx.mlx_array,
};

fn makeSentinel(handle_id: usize) mlx.mlx_array {
    const vals = [_]i64{ MAGIC_FITQ, @intCast(handle_id) };
    const sh = [_]c_int{2};
    return mlx.mlx_array_new_data(@ptrCast(&vals), &sh, 1, .int64);
}

fn insertEntry(entry: Entry, primary_w: mlx.mlx_array) !Pair {
    const st = state();
    st.mu.lock();
    defer st.mu.unlock();
    const id = st.entries.items.len + 1;
    try st.entries.append(std.heap.c_allocator, entry);
    return .{ .w = retain(primary_w), .sc = makeSentinel(id) };
}

pub fn registerPacked(p: PackedDense) !Pair {
    const owned: PackedDense = .{
        .streams = retain(p.streams),
        .s_row = retain(p.s_row),
        .unit_arr = retain(p.unit_arr),
        .sign_in = retainOpt(p.sign_in),
        .out_signs = retainOpt(p.out_signs),
        .ct = p.ct,
        .N = p.N,
        .K = p.K,
        .rot_in = p.rot_in,
        .rot_out = p.rot_out,
        .groups = p.groups,
    };
    return insertEntry(.{ .packed_dense = owned }, p.streams);
}

pub fn registerPlain8(p: Plain8Dense) !Pair {
    const owned: Plain8Dense = .{
        .u8_w = retain(p.u8_w),
        .s_row = retain(p.s_row),
        .sign_in = retainOpt(p.sign_in),
        .out_signs = retainOpt(p.out_signs),
        .N = p.N,
        .K = p.K,
        .rot_in = p.rot_in,
        .rot_out = p.rot_out,
    };
    return insertEntry(.{ .plain8_dense = owned }, p.u8_w);
}

fn makeZeroOffsetView(a: mlx.mlx_array) mlx.mlx_array {
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var v = mlx.mlx_array_new();
    const n_tot = mlx.mlx_array_size(a);
    const view_len: c_int = @intCast(@min(n_tot, 2048));
    if (view_len <= 0) return retain(a);
    const st = [_]c_int{0};
    const ed = [_]c_int{view_len};
    const sd = [_]c_int{1};
    if (mlx.mlx_slice(&v, a, &st, 1, &ed, 1, &sd, 1, s) == 0 and mlx.mlx_array_eval(v) == 0) {
        return v;
    }
    _ = mlx.mlx_array_free(v);
    return retain(a);
}

pub fn registerMoeBank(m: MoeBank) !Pair {
    const owned_streams = retain(m.streams);
    const owned: MoeBank = .{
        .streams = owned_streams,
        .streams_view = makeZeroOffsetView(owned_streams),
        .s_row = retain(m.s_row),
        .out_signs = retain(m.out_signs),
        .exp_meta = retain(m.exp_meta),
        .sign_in_shared = retainOpt(m.sign_in_shared),
        .sign_in_per_expert = retainOpt(m.sign_in_per_expert),
        .E = m.E,
        .N = m.N,
        .N_full = if (m.N_full > 0) m.N_full else m.N,
        .row_off = m.row_off,
        .K = m.K,
        .rot_in = m.rot_in,
        .rot_out = m.rot_out,
    };
    return insertEntry(.{ .moe_bank = owned }, m.streams);
}

fn handleIdOf(sc: mlx.mlx_array) ?usize {
    if (sc.ctx == null) return null;
    if (mlx.mlx_array_dtype(sc) != .int64) return null;
    if (mlx.mlx_array_ndim(sc) != 1) return null;
    const sh = mlx.getShape(sc);
    if (sh.len != 1 or sh[0] != 2) return null;
    const ptr = mlx.mlx_array_data_int64(sc) orelse return null;
    if (ptr[0] != MAGIC_FITQ) return null;
    if (ptr[1] <= 0) return null;
    return @intCast(ptr[1]);
}

pub fn claims(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    if (w.ctx == null) return false;
    return handleIdOf(sc) != null;
}

pub fn isFitq(w: mlx.mlx_array, sc: mlx.mlx_array) bool {
    return claims(w, sc);
}

pub fn getEntry(sc: mlx.mlx_array) ?Entry {
    const id = handleIdOf(sc) orelse return null;
    const st = state();
    st.mu.lock();
    defer st.mu.unlock();
    if (id == 0 or id > st.entries.items.len) return null;
    return st.entries.items[id - 1];
}

pub fn moeExperts(sc: mlx.mlx_array) usize {
    const entry = getEntry(sc) orelse return 0;
    return switch (entry) {
        .moe_bank => |m| @intCast(m.E),
        else => 0,
    };
}

pub fn setGrouped(sc: mlx.mlx_array, groups: usize) void {
    const id = handleIdOf(sc) orelse return;
    const st = state();
    st.mu.lock();
    defer st.mu.unlock();
    if (id == 0 or id > st.entries.items.len) return;
    switch (st.entries.items[id - 1]) {
        .packed_dense => |*p| p.groups = groups,
        else => {},
    }
}

/// Foreign `linear(x, w, sc, s)`: runs dense FITQ packed or plain8 matmul.
pub fn linear(x: mlx.mlx_array, _: mlx.mlx_array, sc: mlx.mlx_array, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    const entry = getEntry(sc) orelse return error.InvalidFitqHandle;
    switch (entry) {
        .packed_dense => |p| {
            if (p.groups > 1) return linearGroupedPacked(x, p, p.groups, s);
            return kernels.linearPacked(x, p.streams, p.s_row, p.unit_arr, p.sign_in, p.out_signs, p.ct, p.N, p.K, p.rot_in, p.rot_out, 0, s);
        },
        .plain8_dense => |p| {
            return kernels.linearPlain8(x, p.u8_w, p.s_row, p.sign_in, p.out_signs, p.N, p.K, p.rot_in, p.rot_out, s);
        },
        .moe_bank => return error.FitqMoeCalledAsLinear,
    }
}

/// Grouped linear (DeepSeek-V4.1 `wo_a`): `x` has shape `[L, groups, K]` -> returns `[L, groups, N/groups]`.
pub fn linearGrouped(x: mlx.mlx_array, _: mlx.mlx_array, sc: mlx.mlx_array, groups: usize, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    const entry = getEntry(sc) orelse return error.InvalidFitqHandle;
    switch (entry) {
        .packed_dense => |p| return linearGroupedPacked(x, p, groups, s),
        .plain8_dense => |p| return linearGroupedPlain8(x, p, groups, s),
        else => return error.FitqUnsupportedGrouped,
    }
}

fn linearGroupedPlain8(x: mlx.mlx_array, p: Plain8Dense, groups: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const g_i: c_int = @intCast(groups);
    if (@mod(p.N, g_i) != 0) return error.BadShape;
    const ol: c_int = @divExact(p.N, g_i);
    if (p.rot_out > 1 and @mod(ol, @as(c_int, @intCast(p.rot_out))) != 0) return error.BadShape;
    return kernels.linearPlain8Grouped(x, p.u8_w, p.s_row, p.sign_in, p.out_signs, ol, p.K, g_i, p.rot_in, p.rot_out, s);
}

fn linearGroupedPacked(x: mlx.mlx_array, p: PackedDense, groups: usize, s: mlx.mlx_stream) !mlx.mlx_array {
    const g_i: c_int = @intCast(groups);
    if (@mod(p.N, g_i) != 0) return error.BadShape;
    const ol: c_int = @divExact(p.N, g_i);
    if (@mod(ol, 16) != 0) return error.BadShape;
    if (p.rot_out > 1 and @mod(ol, @as(c_int, @intCast(p.rot_out))) != 0) return error.BadShape;
    return kernels.linearPackedGrouped(x, p.streams, p.s_row, p.unit_arr, p.sign_in, p.out_signs, p.ct, ol, p.K, g_i, p.rot_in, p.rot_out, 0, s);
}

/// Foreign `gather(x, w, sc, lhs_idx, rhs_idx, sorted, s)` matching MLX `gather_qmm` / `gguf.gatherLinear` shape contract!
/// `x`: `[..., 1, K]`, `rhs_idx`: `[...os]` -> returns `[...os, 1, N]`.
pub fn gather(
    x: mlx.mlx_array,
    _: mlx.mlx_array,
    sc: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    sorted: bool,
    s: mlx.mlx_stream,
) anyerror!mlx.mlx_array {
    const entry = getEntry(sc) orelse return error.InvalidFitqHandle;
    const m = switch (entry) {
        .moe_bank => |mb| mb,
        else => return error.FitqLinearCalledAsGather,
    };

    const xs = mlx.getShape(x);
    if (xs.len < 2 or xs[xs.len - 1] != m.K) return error.BadShape;
    const x_rows: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(m.K))));
    const os = mlx.getShape(rhs_idx);
    const n_out: c_int = @intCast(mlx.mlx_array_size(rhs_idx));
    if (os.len + 2 > 8 or n_out == 0) return error.BadShape;

    var x_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_in);
    if (lhs_idx.ctx != null and (x_rows > 1 or m.sign_in_per_expert != null)) {
        if (mlx.mlx_array_size(lhs_idx) != mlx.mlx_array_size(rhs_idx)) return error.BadShape;
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ x_rows, m.K }, 2, s));
        var lhs_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lhs_flat);
        try mlx.check(mlx.mlx_reshape(&lhs_flat, lhs_idx, &[_]c_int{n_out}, 1, s));
        try mlx.check(mlx.mlx_take_axis(&x_in, flat, lhs_flat, 0, s));
    } else {
        if (@mod(n_out, x_rows) != 0) return error.BadShape;
        try mlx.check(mlx.mlx_reshape(&x_in, x, &[_]c_int{ x_rows, m.K }, 2, s));
    }

    const y2 = try kernels.gatherMoePackedSliced(
        x_in,
        if (m.streams_view.ctx != null) m.streams_view else m.streams,
        m.s_row,
        m.out_signs,
        m.exp_meta,
        rhs_idx,
        m.sign_in_shared,
        m.sign_in_per_expert,
        m.N,
        m.N_full,
        m.row_off,
        m.K,
        m.rot_in,
        m.rot_out,
        sorted,
        s,
    );
    defer _ = mlx.mlx_array_free(y2);

    var out_shape: [8]c_int = undefined;
    @memcpy(out_shape[0..os.len], os);
    out_shape[os.len] = 1;
    out_shape[os.len + 1] = m.N;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, y2, &out_shape, os.len + 2, s));
    return out;
}

/// Fused FITQ MoE FFN (gate_up + rot_out/SwiGLU/rot_in + down + rot_out/combine/shared) in 5 launches (vs 8)!
/// Returns null if geometry does not match the fast fused path (caller falls back to unfused).
pub fn moeFfnFused(
    x: mlx.mlx_array,
    gu_sc: mlx.mlx_array,
    dn_sc: mlx.mlx_array,
    lhs_idx: mlx.mlx_array,
    rhs_idx: mlx.mlx_array,
    wts: mlx.mlx_array,
    inv_opt: ?mlx.mlx_array,
    sh: mlx.mlx_array,
    swiglu_limit: f32,
    sorted: bool,
    s: mlx.mlx_stream,
) anyerror!?mlx.mlx_array {
    const gu_e = getEntry(gu_sc) orelse return null;
    const dn_e = getEntry(dn_sc) orelse return null;
    const gu = switch (gu_e) { .moe_bank => |mb| mb, else => return null };
    const dn = switch (dn_e) { .moe_bank => |mb| mb, else => return null };
    if (gu.row_off != 0 or gu.N != gu.N_full or dn.row_off != 0 or dn.N != dn.N_full) return null;
    if (gu.rot_out != 128 or dn.rot_in != 256 or dn.rot_out != 128) return null;
    if (gu.N != dn.K * 2 or @mod(dn.K, 256) != 0 or @mod(dn.N, 128) != 0) return null;
    const dn_sipe = dn.sign_in_per_expert orelse return null;

    const L: c_int = @intCast(@divExact(mlx.mlx_array_size(x), @as(usize, @intCast(gu.K))));
    const n_out: c_int = @intCast(mlx.mlx_array_size(rhs_idx));
    if (L <= 0 or n_out <= 0 or @mod(n_out, L) != 0) return null;
    const K_topk: c_int = @divExact(n_out, L);
    const dt = mlx.mlx_array_dtype(x);

    var ids_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_flat);
    try mlx.check(mlx.mlx_reshape(&ids_flat, rhs_idx, &[_]c_int{n_out}, 1, s));
    var ids_u32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ids_u32);
    try mlx.check(mlx.mlx_astype(&ids_u32, ids_flat, .uint32, s));

    // Check if gate_up can use direct lhs_idx indirection in multi-row sorted gather (skips take_axis + 6x RHT!)
    const will_nax_gu = kernels.useNaxMoe(sorted, n_out, gu.E, 1, dt, gu.N, gu.K);
    const use_direct_lhs = sorted and !will_nax_gu and n_out >= 12 and gu.E <= 1024 and lhs_idx.ctx != null and L > 1 and gu.sign_in_shared != null;

    var lhs_u32 = mlx.mlx_array_new();
    var has_lhs_u32 = false;
    defer if (has_lhs_u32) { _ = mlx.mlx_array_free(lhs_u32); };

    var x_in = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_in);
    var x_rows: c_int = L;
    if (use_direct_lhs) {
        try mlx.check(mlx.mlx_reshape(&x_in, x, &[_]c_int{ L, gu.K }, 2, s));
        var lf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lf);
        try mlx.check(mlx.mlx_reshape(&lf, lhs_idx, &[_]c_int{n_out}, 1, s));
        try mlx.check(mlx.mlx_astype(&lhs_u32, lf, .uint32, s));
        has_lhs_u32 = true;
    } else if (lhs_idx.ctx != null and L > 1 and (gu.rot_in <= 1 or gu.sign_in_shared != null)) {
        // 6x less RHT on prefill: rotate [L, K] FIRST, then take_axis to [n_out, K]!
        try mlx.check(mlx.mlx_reshape(&x_in, x, &[_]c_int{ L, gu.K }, 2, s));
        var lf = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lf);
        try mlx.check(mlx.mlx_reshape(&lf, lhs_idx, &[_]c_int{n_out}, 1, s));
        try mlx.check(mlx.mlx_astype(&lhs_u32, lf, .uint32, s));
        has_lhs_u32 = true;
        x_rows = n_out;
    } else if (lhs_idx.ctx != null and L > 1) {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_reshape(&flat, x, &[_]c_int{ L, gu.K }, 2, s));
        var lhs_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(lhs_flat);
        try mlx.check(mlx.mlx_reshape(&lhs_flat, lhs_idx, &[_]c_int{n_out}, 1, s));
        try mlx.check(mlx.mlx_take_axis(&x_in, flat, lhs_flat, 0, s));
        x_rows = n_out;
    } else {
        try mlx.check(mlx.mlx_reshape(&x_in, x, &[_]c_int{ L, gu.K }, 2, s));
    }
    const post_take_rht = has_lhs_u32 and !use_direct_lhs;
    const gu_xdiv: c_int = @divExact(n_out, x_rows);
    const gu_nax = kernels.useNaxMoe(sorted, n_out, gu.E, gu_xdiv, dt, gu.N, gu.K);
    const gu_pre_dt: mlx.mlx_dtype = if (gu_nax) .bfloat16 else .float32;

    // 1. gate_up input RHT + blk_sums (only L rows on BOTH direct_lhs AND shared-sign prefill!)
    const gu_pre_raw = if (gu.rot_in > 1)
        if (gu.sign_in_shared) |si|
            try kernels.prepXRotAndSum(x_in, si, gu.rot_in, gu_pre_dt, s)
        else if (gu.sign_in_per_expert) |sipe|
            try kernels.prepMoeXRotAndSum(x_in, sipe, ids_u32, gu.rot_in, gu_pre_dt, s)
        else
            return null
    else
        try kernels.prepXRotAndSum(x_in, null, 1, gu_pre_dt, s);
    var gu_pre = gu_pre_raw;
    if (post_take_rht) {
        defer _ = mlx.mlx_array_free(gu_pre_raw.x_f32);
        defer _ = mlx.mlx_array_free(gu_pre_raw.blk_sums);
        var x_taken = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(x_taken);
        try mlx.check(mlx.mlx_take_axis(&x_taken, gu_pre_raw.x_f32, lhs_u32, 0, s));
        var bs_taken = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bs_taken);
        try mlx.check(mlx.mlx_take_axis(&bs_taken, gu_pre_raw.blk_sums, lhs_u32, 0, s));
        gu_pre = .{ .x_f32 = x_taken, .blk_sums = bs_taken, .nblk = gu_pre_raw.nblk };
    }
    defer _ = mlx.mlx_array_free(gu_pre.x_f32);
    defer _ = mlx.mlx_array_free(gu_pre.blk_sums);

    // 2. raw gate_up gather (multi-row tile_m=4 reads each expert ONCE!)
    const raw_gu = try kernels.gatherMoeRawFromPrepped(
        gu_pre.x_f32, gu_pre.blk_sums, gu_pre.nblk,
        if (gu.streams_view.ctx != null) gu.streams_view else gu.streams, gu.s_row, gu.exp_meta, ids_u32,
        if (use_direct_lhs) lhs_u32 else null,
        gu.N, gu.N_full, 0, gu.K, gu_xdiv, dt, sorted, s,
    );
    defer _ = mlx.mlx_array_free(raw_gu);

    // 3. FUSED: gate_up rot_out(128) + clampedSwiGLU*wts + down rot_in(256) + blk_sums!
    const dn_nax = kernels.useNaxMoe(sorted, n_out, dn.E, 1, dt, dn.N, dn.K);
    const dn_pre_dt: mlx.mlx_dtype = if (dn_nax) .bfloat16 else .float32;
    const lim_vals = [_]f32{swiglu_limit};
    const lim_sh = [_]c_int{1};
    const lim_arr = mlx.mlx_array_new_data(@ptrCast(&lim_vals), &lim_sh, 1, .float32);
    defer _ = mlx.mlx_array_free(lim_arr);

    const dn_pre = try kernels.moeRht128SwigluRht256(
        raw_gu, gu.out_signs, dn_sipe, ids_u32, wts, lim_arr, dn.K, dn_pre_dt, s,
    );
    defer _ = mlx.mlx_array_free(dn_pre.x_f32);
    defer _ = mlx.mlx_array_free(dn_pre.blk_sums);

    // 4. raw down gather (NO trailing rot_out!)
    const raw_dn = try kernels.gatherMoeRawFromPrepped(
        dn_pre.x_f32, dn_pre.blk_sums, dn_pre.nblk,
        if (dn.streams_view.ctx != null) dn.streams_view else dn.streams, dn.s_row, dn.exp_meta, ids_u32,
        null,
        dn.N, dn.N_full, 0, dn.K, 1, dt, sorted, s,
    );
    defer _ = mlx.mlx_array_free(raw_dn);

    // 5. FUSED zero-barrier: down rot_out(128) + top-K combine + shared add!
    return try kernels.moeRht128Combine(raw_dn, dn.out_signs, ids_u32, inv_opt, sh, L, K_topk, dn.N, s);
}


fn sameOptU32Array(a_opt: ?mlx.mlx_array, b_opt: ?mlx.mlx_array) bool {
    if (a_opt == null and b_opt == null) return true;
    if (a_opt == null or b_opt == null) return false;
    const a = a_opt.?;
    const b = b_opt.?;
    if (a.ctx == b.ctx) return true;
    if (mlx.mlx_array_size(a) != mlx.mlx_array_size(b)) return false;
    if (mlx.mlx_array_eval(a) != 0 or mlx.mlx_array_eval(b) != 0) return false;
    const pa = mlx.mlx_array_data_uint32(a) orelse return false;
    const pb = mlx.mlx_array_data_uint32(b) orelse return false;
    const n = mlx.mlx_array_size(a);
    return std.mem.eql(u32, pa[0..n], pb[0..n]);
}

fn concatAxis0Eval(a: mlx.mlx_array, b: mlx.mlx_array, s: mlx.mlx_stream) !mlx.mlx_array {
    const arrs = [_]mlx.mlx_array{ a, b };
    const vec = mlx.mlx_vector_array_new_data(&arrs, 2);
    defer _ = mlx.mlx_vector_array_free(vec);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

/// Fuse two dense FITQ linears (a, b) along output rows (axis=0) when formats, K, rotations, unit, and sign_in match!
/// Automatically unlocks load-time q_kv (wq_a+wkv) and shared_gu (shared.w1+w3) across all 40 Wave B layers!
pub fn fuseDenseRows(a_sc: mlx.mlx_array, b_sc: mlx.mlx_array, s: mlx.mlx_stream) !?Pair {
    const ea = getEntry(a_sc) orelse return null;
    const eb = getEntry(b_sc) orelse return null;
    switch (ea) {
        .packed_dense => |pa| {
            const pb = switch (eb) {
                .packed_dense => |x| x,
                else => return null,
            };
            if (pa.ct != pb.ct or pa.K != pb.K or pa.rot_in != pb.rot_in or pa.rot_out != pb.rot_out) return null;
            if (pa.groups != 1 or pb.groups != 1) return null;
            if ((pa.out_signs == null) != (pb.out_signs == null)) return null;
            if (pa.out_signs != null and (@mod(pa.N, 32) != 0 or @mod(pb.N, 32) != 0)) return null;
            if (mlx.mlx_array_eval(pa.unit_arr) != 0 or mlx.mlx_array_eval(pb.unit_arr) != 0) return null;
            const ua = (mlx.mlx_array_data_float32(pa.unit_arr) orelse return null)[0];
            const ub = (mlx.mlx_array_data_float32(pb.unit_arr) orelse return null)[0];
            if (@abs(ua - ub) > 1e-7) return null;
            if (!sameOptU32Array(pa.sign_in, pb.sign_in)) return null;
            const streams = try concatAxis0Eval(pa.streams, pb.streams, s);
            defer _ = mlx.mlx_array_free(streams);
            const s_row = try concatAxis0Eval(pa.s_row, pb.s_row, s);
            defer _ = mlx.mlx_array_free(s_row);
            const out_signs: ?mlx.mlx_array = if (pa.out_signs) |osa| try concatAxis0Eval(osa, pb.out_signs.?, s) else null;
            defer if (out_signs) |os| { _ = mlx.mlx_array_free(os); };
            return try registerPacked(.{
                .streams = streams,
                .s_row = s_row,
                .unit_arr = pa.unit_arr,
                .sign_in = pa.sign_in,
                .out_signs = out_signs,
                .ct = pa.ct,
                .N = pa.N + pb.N,
                .K = pa.K,
                .rot_in = pa.rot_in,
                .rot_out = pa.rot_out,
                .groups = 1,
            });
        },
        .plain8_dense => |pa| {
            const pb = switch (eb) {
                .plain8_dense => |x| x,
                else => return null,
            };
            if (pa.K != pb.K or pa.rot_in != pb.rot_in or pa.rot_out != pb.rot_out) return null;
            if ((pa.out_signs == null) != (pb.out_signs == null)) return null;
            if (pa.out_signs != null and (@mod(pa.N, 32) != 0 or @mod(pb.N, 32) != 0)) return null;
            if (!sameOptU32Array(pa.sign_in, pb.sign_in)) return null;
            const u8_w = try concatAxis0Eval(pa.u8_w, pb.u8_w, s);
            defer _ = mlx.mlx_array_free(u8_w);
            const s_row = try concatAxis0Eval(pa.s_row, pb.s_row, s);
            defer _ = mlx.mlx_array_free(s_row);
            const out_signs: ?mlx.mlx_array = if (pa.out_signs) |osa| try concatAxis0Eval(osa, pb.out_signs.?, s) else null;
            defer if (out_signs) |os| { _ = mlx.mlx_array_free(os); };
            return try registerPlain8(.{
                .u8_w = u8_w,
                .s_row = s_row,
                .sign_in = pa.sign_in,
                .out_signs = out_signs,
                .N = pa.N + pb.N,
                .K = pa.K,
                .rot_in = pa.rot_in,
                .rot_out = pa.rot_out,
            });
        },
        else => return null,
    }
}

pub fn clampedSwiglu(g: mlx.mlx_array, u: mlx.mlx_array, limit: f32, s: mlx.mlx_stream) anyerror!mlx.mlx_array {
    return kernels.clampedSwiglu(g, u, limit, s);
}
