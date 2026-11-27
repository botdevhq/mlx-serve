//! Trained DeepSeek-V4.1 DSpark drafter delta loader & context-gated head runtime (`--dspark-delta`).
//!
//! Conforms to `research/drafter-kd-shard-format-20261124.md` §6 (`dspark-delta-v1`) for the Milestone 4
//! winning architecture (`gated` + `lora` / `dense`, plus `vanilla`; `selector`, `viterbi`, and `rnn` dropped):
//! - Default-off behind `--dspark-delta <path>` (`MLX_SERVE_DSPARK_DELTA`). When unset: 0 overhead, 0 diffs.
//! - Frozen 13.59B MXFP4 routed stage experts (`mtp.*.ffn.experts.*`) are NEVER touched (refused if present).
//! - Trunk weights (`layers.*`, `embed`, `head`, `norm`) and dropped head tensors (`selector.*`, `rnn_*`) are
//!   refused fail-closed before MLX opens the file.
//! - Preserves native MXFP8 weight format + fused `shared_gu` across LoRA/dense merges so all fused M5 Ultra
//!   DSpark stage kernels (`stageInputFused`, `wq_b`, `stageMoeFused` `stagebw` at `B=7/8`) remain engaged.
//! - Exact verification invariant: only draft proposals & confidence change; verify decides every emitted token.

const std = @import("std");
const env = @import("../../../env.zig");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../../sdk/util/log.zig");
const hybrid = @import("../../../sdk/weights/hybrid.zig");
const Weights = @import("../../../sdk/weights/resident.zig").Weights;
const weights_load = @import("../../../sdk/weights/load.zig");
const dsv41 = @import("../deepseek_v41.zig");

const A = mlx.mlx_array;
const S = mlx.mlx_stream;
const Scope = dsv41.Scope;
const none: A = .{ .ctx = null };

pub const HeadKind = enum { vanilla, gated };

/// Plain struct (no tagged union) so `deepseek_v41.collectArrays` evaluates every active array cleanly.
pub const HeadExt = struct {
    kind: HeadKind = .vanilla,
    // Context-gated Markov: `g_k = 1 + tanh(h_k @ gate_w^T + gate_b)`, `eff_k = markov_embed[prev] * g_k`
    gate_w: A = none, // f32 [rank, dim]
    gate_b: A = none, // f32 [rank]
};

pub const PostLora = struct {
    a: A = none, // f32 [r, dim]
    b: A = none, // f32 [dim, r]
    scale: f32 = 0.0,
};

pub const DeltaMeta = struct {
    head_kind: HeadKind = .vanilla,
    block_size: usize = 0, // 0 = keep pack's ds_block
    lora_rank: usize = 0,
    lora_alpha: f32 = 0.0,
    n_stages: usize = 0,
    dim: usize = 0,
    vocab_size: usize = 0,
    markov_rank: usize = 0,
    data_bytes: u64 = 0,
    tensor_count: usize = 0,
};

pub const DeltaError = error{
    DsparkDeltaMissing,
    DsparkDeltaFile,
    DsparkDeltaSchema,
    DsparkDeltaMeta,
    DsparkDeltaForeign,
    DsparkDeltaFrozenExperts,
    DsparkDeltaMissingTensor,
    DsparkDeltaShape,
};

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn preadAll(fd: std.c.fd_t, dst: []u8, off: u64) bool {
    var done: usize = 0;
    while (done < dst.len) {
        const n = std.c.pread(fd, dst.ptr + done, dst.len - done, @intCast(off + done));
        if (n <= 0) return false;
        done += @intCast(n);
    }
    return true;
}

/// Active `--dspark-delta` path from env, or null when unset / `"off"` / `"none"`.
pub fn activePath() ?[]const u8 {
    const raw = env.span(.MLX_SERVE_DSPARK_DELTA) orelse return null;
    const t = std.mem.trim(u8, raw, " \t");
    if (t.len == 0 or std.mem.eql(u8, t, "off") or std.mem.eql(u8, t, "none")) return null;
    return t;
}

/// Strict allowlist of `dspark-delta-v1` tensor keys supported for `vanilla` / `gated` + `lora` / `dense`.
/// Rejects trunk weights, frozen routed experts, dropped `selector.*` / `rnn_*` tensors, and typos.
pub fn isAllowedDeltaKey(name: []const u8) bool {
    if (!std.mem.startsWith(u8, name, "mtp.")) return false;
    const rest0 = name["mtp.".len..];
    const dot = std.mem.indexOfScalar(u8, rest0, '.') orelse return false;
    if (dot == 0) return false;
    const si = std.fmt.parseInt(usize, rest0[0..dot], 10) catch return false;
    const tail = rest0[dot + 1 ..];

    if (si == 0) {
        if (std.mem.eql(u8, tail, "main_norm.weight") or
            std.mem.eql(u8, tail, "main_proj.weight") or
            std.mem.eql(u8, tail, "main_proj.lora_a") or
            std.mem.eql(u8, tail, "main_proj.lora_b")) return true;
    }

    const exact = [_][]const u8{
        "attn_norm.weight",
        "ffn_norm.weight",
        "norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "attn.attn_sink",
        "attn.wo_a.weight",
        "attn.wq_a.weight",
        "attn.wq_a.lora_a",
        "attn.wq_a.lora_b",
        "attn.wq_b.weight",
        "attn.wq_b.lora_a",
        "attn.wq_b.lora_b",
        "attn.wkv.weight",
        "attn.wkv.lora_a",
        "attn.wkv.lora_b",
        "attn.wo_b.weight",
        "attn.wo_b.lora_a",
        "attn.wo_b.lora_b",
        "ffn.gate.weight",
        "ffn.gate.bias",
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w1.lora_a",
        "ffn.shared_experts.w1.lora_b",
        "ffn.shared_experts.w2.weight",
        "ffn.shared_experts.w2.lora_a",
        "ffn.shared_experts.w2.lora_b",
        "ffn.shared_experts.w3.weight",
        "ffn.shared_experts.w3.lora_a",
        "ffn.shared_experts.w3.lora_b",
        "markov_head.embed.weight",
        "markov_head.head.weight",
        "markov_head.gate_proj.weight",
        "markov_head.gate_proj.bias",
        "confidence_head.proj.weight",
        "post_lora.lora_a",
        "post_lora.lora_b",
    };
    for (exact) |k| if (std.mem.eql(u8, tail, k)) return true;
    return false;
}

fn parseOptPosInt(md: std.json.ObjectMap, key: []const u8) !usize {
    const v = md.get(key) orelse return 0;
    if (v != .string) return error.DsparkDeltaMeta;
    const n = std.fmt.parseInt(usize, v.string, 10) catch return error.DsparkDeltaMeta;
    if (n == 0) return error.DsparkDeltaMeta;
    return n;
}

/// Fail-closed pre-load validation of a `dspark-delta-v1` safetensors file BEFORE MLX touches it.
pub fn validateFile(gpa: std.mem.Allocator, path: [:0]const u8, max_block: usize) !DeltaMeta {
    const fd = std.c.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, @as(std.c.mode_t, 0));
    if (fd < 0) {
        log.err("deepseek_v41: DSpark delta file {s}: cannot open\n", .{path});
        return error.DsparkDeltaMissing;
    }
    defer _ = std.c.close(fd);
    const sz = std.c.lseek(fd, 0, std.c.SEEK.END);
    if (sz < 8) {
        log.err("deepseek_v41: DSpark delta file {s}: truncated\n", .{path});
        return error.DsparkDeltaFile;
    }
    const size: u64 = @intCast(sz);

    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    var lenb: [8]u8 = undefined;
    if (!preadAll(fd, &lenb, 0)) return error.DsparkDeltaFile;
    const total = hybrid.headerLen(&lenb) catch {
        log.err("deepseek_v41: DSpark delta file {s}: invalid safetensors header length\n", .{path});
        return error.DsparkDeltaFile;
    };
    if (total > size) {
        log.err("deepseek_v41: DSpark delta file {s}: header exceeds file size\n", .{path});
        return error.DsparkDeltaFile;
    }
    const prefix = try a.alloc(u8, @intCast(total));
    if (!preadAll(fd, prefix, 0)) return error.DsparkDeltaFile;

    const tensors = hybrid.parseHeader(a, prefix, size) catch {
        log.err("deepseek_v41: DSpark delta file {s}: malformed safetensors header\n", .{path});
        return error.DsparkDeltaFile;
    };

    const root = std.json.parseFromSliceLeaky(std.json.Value, a, prefix[8..@intCast(total)], .{}) catch return error.DsparkDeltaFile;
    if (root != .object) return error.DsparkDeltaFile;
    const md_val = root.object.get("__metadata__") orelse {
        log.err("deepseek_v41: DSpark delta file {s}: missing __metadata__\n", .{path});
        return error.DsparkDeltaSchema;
    };
    if (md_val != .object) return error.DsparkDeltaSchema;
    const md = md_val.object;

    const schema = blk: {
        const v = md.get("schema") orelse return error.DsparkDeltaSchema;
        if (v != .string) return error.DsparkDeltaSchema;
        break :blk v.string;
    };
    if (!std.mem.eql(u8, schema, "dspark-delta-v1")) {
        log.err("deepseek_v41: DSpark delta file {s}: unexpected schema '{s}' (expected dspark-delta-v1)\n", .{ path, schema });
        return error.DsparkDeltaSchema;
    }

    var meta: DeltaMeta = .{ .tensor_count = tensors.len };
    if (md.get("head_type")) |hv| {
        if (hv != .string) return error.DsparkDeltaMeta;
        if (std.mem.eql(u8, hv.string, "vanilla")) {
            meta.head_kind = .vanilla;
        } else if (std.mem.eql(u8, hv.string, "gated")) {
            meta.head_kind = .gated;
        } else {
            log.err("deepseek_v41: DSpark delta file {s}: unsupported head_type '{s}' (supported: vanilla, gated)\n", .{ path, hv.string });
            return error.DsparkDeltaMeta;
        }
    }
    if (md.get("block_size")) |bv| {
        if (bv != .string) return error.DsparkDeltaMeta;
        const b = std.fmt.parseInt(usize, bv.string, 10) catch return error.DsparkDeltaMeta;
        if (b == 0 or b > max_block) {
            log.err("deepseek_v41: DSpark delta file {s}: invalid block_size {d} (must be 1..{d})\n", .{ path, b, max_block });
            return error.DsparkDeltaMeta;
        }
        meta.block_size = b;
    }
    if (md.get("lora_rank")) |rv| {
        if (rv != .string) return error.DsparkDeltaMeta;
        meta.lora_rank = std.fmt.parseInt(usize, rv.string, 10) catch return error.DsparkDeltaMeta;
    }
    if (md.get("lora_alpha")) |av| {
        if (av != .string) return error.DsparkDeltaMeta;
        const al = std.fmt.parseFloat(f32, av.string) catch return error.DsparkDeltaMeta;
        if (!std.math.isFinite(al) or al < 0) return error.DsparkDeltaMeta;
        meta.lora_alpha = al;
    } else if (meta.lora_rank > 0) {
        meta.lora_alpha = @floatFromInt(meta.lora_rank);
    }
    meta.n_stages = try parseOptPosInt(md, "n_stages");
    meta.dim = try parseOptPosInt(md, "dim");
    meta.vocab_size = try parseOptPosInt(md, "vocab_size");
    meta.markov_rank = try parseOptPosInt(md, "markov_rank");

    var data_bytes: u64 = 0;
    for (tensors) |t| {
        data_bytes += t.end - t.start;
        if (dsv41.isStageExpertKey(t.name)) {
            log.err("deepseek_v41: DSpark delta file {s}: frozen routed expert tensor '{s}' refused\n", .{ path, t.name });
            return error.DsparkDeltaFrozenExperts;
        }
        if (!isAllowedDeltaKey(t.name)) {
            log.err("deepseek_v41: DSpark delta file {s}: unsupported/foreign tensor '{s}' refused\n", .{ path, t.name });
            return error.DsparkDeltaForeign;
        }
    }
    meta.data_bytes = data_bytes;
    return meta;
}

fn isMxfp8Lin(lin: dsv41.Lin) bool {
    return lin.s.ctx != null and lin.b.ctx == null and lin.qp.mode == .mxfp8 and lin.qp.bits == 8 and lin.qp.group_size == 32;
}

fn ownCastEval(m: *dsv41.Dsv41Model, src: A, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&o, src, dt, m.s));
    const owned = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(owned));
    return owned;
}

fn dequantToF32(s: S, lin: dsv41.Lin) !A {
    if (lin.s.ctx == null) {
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&o, lin.w, .float32, s));
        return o;
    }
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_dequantize(
        &o,
        lin.w,
        lin.s,
        lin.b,
        mlx.mlx_optional_int.some(@intCast(lin.qp.group_size)),
        mlx.mlx_optional_int.some(@intCast(lin.qp.bits)),
        lin.qp.mode.cstr(),
        none,
        .{ .value = .float32, .has_value = true },
        s,
    ));
    return o;
}

fn quantizeMxfp8Owned(m: *dsv41.Dsv41Model, src_f32: A) !dsv41.Lin {
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, src_f32, m.act, m.s));
    var qv = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qv);
    try mlx.check(mlx.mlx_quantize(&qv, bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", none, m.s));
    var q = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&q, qv, 0));
    const qw = try m.own(q);
    var sc = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_vector_array_get(&sc, qv, 1));
    const qs = try m.own(sc);
    const pair = [_]A{ qw, qs };
    const ev = mlx.mlx_vector_array_new_data(&pair, pair.len);
    defer _ = mlx.mlx_vector_array_free(ev);
    try mlx.check(mlx.mlx_eval(ev));
    return .{ .w = qw, .s = qs, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
}

fn expectShape1D(a: A, n0: usize) !void {
    const sh = mlx.getShape(a);
    if (sh.len != 1 or sh[0] < 0 or @as(usize, @intCast(sh[0])) != n0) return error.DsparkDeltaShape;
}

fn expectShape2D(a: A, n0: usize, n1: usize) !void {
    const sh = mlx.getShape(a);
    if (sh.len != 2 or sh[0] < 0 or sh[1] < 0 or @as(usize, @intCast(sh[0])) != n0 or @as(usize, @intCast(sh[1])) != n1) return error.DsparkDeltaShape;
}

/// Apply either a dense replacement `<key>.weight` or LoRA pair `<key>.lora_a` + `<key>.lora_b` onto `lin`.
/// Preserves MXFP8 when the base `lin` was MXFP8 so fused M5 stage kernels (`stageInputFused`, `wq_b`, `stagebw`) stay on.
pub fn patchLin(m: *dsv41.Dsv41Model, dw: *Weights, lin: *dsv41.Lin, base_key: []const u8, meta: DeltaMeta) !bool {
    const preserve_mxfp8 = isMxfp8Lin(lin.*) and m.act == .bfloat16;

    var kbuf: [192]u8 = undefined;
    const wkey = try std.fmt.bufPrint(&kbuf, "{s}.weight", .{base_key});
    if (dw.get(wkey)) |nw| {
        const wf = try dequantToF32(m.s, lin.*);
        defer _ = mlx.mlx_array_free(wf);
        const wsh = mlx.getShape(wf);
        const nsh = mlx.getShape(nw);
        if (wsh.len != 2 or nsh.len != 2 or wsh[0] != nsh[0] or wsh[1] != nsh[1]) return error.DsparkDeltaShape;
        if (preserve_mxfp8 and @mod(wsh[1], 32) == 0) {
            var nwf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nwf);
            try mlx.check(mlx.mlx_astype(&nwf, nw, .float32, m.s));
            lin.* = try quantizeMxfp8Owned(m, nwf);
        } else {
            lin.* = .{ .w = try ownCastEval(m, nw, m.act) };
        }
        return true;
    }

    var abuf: [192]u8 = undefined;
    var bbuf: [192]u8 = undefined;
    const akey = try std.fmt.bufPrint(&abuf, "{s}.lora_a", .{base_key});
    const bkey = try std.fmt.bufPrint(&bbuf, "{s}.lora_b", .{base_key});
    const la = dw.get(akey) orelse {
        if (dw.get(bkey) != null) return error.DsparkDeltaMissingTensor;
        return false;
    };
    const lb = dw.get(bkey) orelse return error.DsparkDeltaMissingTensor;
    const ash = mlx.getShape(la);
    const bsh = mlx.getShape(lb);
    if (ash.len != 2 or bsh.len != 2 or ash[0] != bsh[1] or ash[0] <= 0) return error.DsparkDeltaShape;
    const r: usize = @intCast(ash[0]);
    const scale: f32 = if (meta.lora_rank > 0) meta.lora_alpha / @as(f32, @floatFromInt(meta.lora_rank)) else 1.0 / @as(f32, @floatFromInt(r));

    const wf = try dequantToF32(m.s, lin.*);
    defer _ = mlx.mlx_array_free(wf);
    const wsh = mlx.getShape(wf);
    if (wsh.len != 2 or wsh[0] != bsh[0] or wsh[1] != ash[1]) return error.DsparkDeltaShape;

    var la_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(la_f);
    try mlx.check(mlx.mlx_astype(&la_f, la, .float32, m.s));
    var lb_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lb_f);
    try mlx.check(mlx.mlx_astype(&lb_f, lb, .float32, m.s));
    var ba = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ba);
    try mlx.check(mlx.mlx_matmul(&ba, lb_f, la_f, m.s));
    const sc_arr = mlx.mlx_array_new_float(scale);
    defer _ = mlx.mlx_array_free(sc_arr);
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    try mlx.check(mlx.mlx_multiply(&scaled, ba, sc_arr, m.s));
    var merged = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(merged);
    try mlx.check(mlx.mlx_add(&merged, wf, scaled, m.s));

    if (preserve_mxfp8 and @mod(wsh[1], 32) == 0) {
        lin.* = try quantizeMxfp8Owned(m, merged);
    } else {
        lin.* = .{ .w = try ownCastEval(m, merged, m.act) };
    }
    return true;
}

fn sliceAxis0Owned(m: *dsv41.Dsv41Model, src: A, lo: usize, hi: usize) !A {
    const sh = mlx.getShape(src);
    const st = [_]c_int{ 1, 1 };
    const s0 = [_]c_int{ ci(lo), 0 };
    const e0 = [_]c_int{ ci(hi), sh[1] };
    var o = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_slice(&o, src, &s0, 2, &e0, 2, &st, 2, m.s));
    const owned = try m.own(o);
    try mlx.check(mlx.mlx_array_eval(owned));
    return owned;
}

/// If `ly.shared_gu` was fused and a delta targets `shared_experts.w1` or `w3`, unfuse back into `shared[0..2]`.
/// Preserves MXFP8 tensors directly so `refuseSharedGuIfMxfp8` can re-fuse them after `patchLin`.
fn unfuseSharedGuIfNeeded(m: *dsv41.Dsv41Model, ly: *dsv41.Layer) !bool {
    const sgu = ly.shared_gu orelse return false;
    if (isMxfp8Lin(sgu)) {
        const total_rows: usize = @intCast(mlx.getShape(sgu.w)[0]);
        const half = total_rows / 2;
        ly.shared[0] = .{
            .w = try sliceAxis0Owned(m, sgu.w, 0, half),
            .s = try sliceAxis0Owned(m, sgu.s, 0, half),
            .qp = sgu.qp,
        };
        ly.shared[1] = .{
            .w = try sliceAxis0Owned(m, sgu.w, half, total_rows),
            .s = try sliceAxis0Owned(m, sgu.s, half, total_rows),
            .qp = sgu.qp,
        };
        ly.shared_gu = null;
        return true;
    }
    const wf = try dequantToF32(m.s, sgu);
    defer _ = mlx.mlx_array_free(wf);
    const sh = mlx.getShape(wf);
    const total_rows: usize = @intCast(sh[0]);
    const cols: usize = @intCast(sh[1]);
    const half = total_rows / 2;
    var w1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w1);
    var w3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w3);
    const st = [_]c_int{ 1, 1 };
    const s0 = [_]c_int{ 0, 0 };
    const e0 = [_]c_int{ ci(half), ci(cols) };
    const s1 = [_]c_int{ ci(half), 0 };
    const e1 = [_]c_int{ ci(total_rows), ci(cols) };
    try mlx.check(mlx.mlx_slice(&w1, wf, &s0, 2, &e0, 2, &st, 2, m.s));
    try mlx.check(mlx.mlx_slice(&w3, wf, &s1, 2, &e1, 2, &st, 2, m.s));
    ly.shared[0] = .{ .w = try ownCastEval(m, w1, m.act) };
    ly.shared[1] = .{ .w = try ownCastEval(m, w3, m.act) };
    ly.shared_gu = null;
    return false;
}

/// Re-fuse MXFP8 `ly.shared[0]` + `ly.shared[1]` into `ly.shared_gu` so `stageMoeFused` (`stagebw`) stays active.
fn refuseSharedGuIfMxfp8(m: *dsv41.Dsv41Model, ly: *dsv41.Layer) !void {
    if (!isMxfp8Lin(ly.shared[0]) or !isMxfp8Lin(ly.shared[1])) return;
    var out: dsv41.Lin = .{ .w = none, .qp = ly.shared[0].qp };
    inline for (.{ "w", "s" }) |f| {
        const pair = [_]A{ @field(ly.shared[0], f), @field(ly.shared[1], f) };
        const vec = mlx.mlx_vector_array_new_data(&pair, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var o = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&o, vec, 0, m.s));
        const owned = try m.own(o);
        try mlx.check(mlx.mlx_array_eval(owned));
        @field(out, f) = owned;
    }
    ly.shared_gu = out;
    ly.shared[0] = .{ .w = none };
    ly.shared[1] = .{ .w = none };
}

/// Loads and applies `MLX_SERVE_DSPARK_DELTA` if set. Called from `dsv41.init` after DSpark stages load.
pub fn applyFromEnv(m: *dsv41.Dsv41Model) !void {
    const raw = activePath() orelse return;
    const path = try m.gpa.dupeSentinel(u8, raw, 0);
    defer m.gpa.free(path);
    try apply(m, path);
}

/// Validates and applies a `dspark-delta-v1` safetensors file to `m`.
pub fn apply(m: *dsv41.Dsv41Model, path: [:0]const u8) !void {
    if (m.n_mtp == 0 or m.dspark == null) return;
    const meta = try validateFile(m.gpa, path, dsv41.VERIFY_MAX_DRAFTS);

    const ds = &m.dspark.?;
    const rank: usize = @intCast(mlx.getShape(ds.markov_embed)[1]);
    if (meta.n_stages > 0 and meta.n_stages != m.n_mtp) {
        log.err("deepseek_v41: DSpark delta n_stages={d} != model n_mtp={d}\n", .{ meta.n_stages, m.n_mtp });
        return error.DsparkDeltaShape;
    }
    if (meta.dim > 0 and meta.dim != m.cfg.hidden_size) {
        log.err("deepseek_v41: DSpark delta dim={d} != model hidden_size={d}\n", .{ meta.dim, m.cfg.hidden_size });
        return error.DsparkDeltaShape;
    }
    if (meta.vocab_size > 0 and meta.vocab_size != m.vocab) {
        log.err("deepseek_v41: DSpark delta vocab_size={d} != model vocab={d}\n", .{ meta.vocab_size, m.vocab });
        return error.DsparkDeltaShape;
    }
    if (meta.markov_rank > 0 and meta.markov_rank != rank) {
        log.err("deepseek_v41: DSpark delta markov_rank={d} != model rank={d}\n", .{ meta.markov_rank, rank });
        return error.DsparkDeltaShape;
    }

    var dw = Weights.init(m.gpa);
    defer dw.deinit();
    const cpu = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(cpu);
    try weights_load.loadSafetensorsFile(m.gpa, &dw, path, cpu, .{});

    const last = m.n_mtp - 1;
    const d = m.cfg.hidden_size;
    var kbuf: [192]u8 = undefined;
    var patched: usize = 0;

    // Keep `m.ds_block` at the pack's trained base (5) so `--dspark-grow 7` / `GrowGate` and
    // dynamic B in {3, 5, 7} control the per-round draft width via `m.ds_draft_block`.

    // 1. main_proj, main_norm, final norm, markov_head, confidence_head
    if (try patchLin(m, &dw, &ds.main_proj, "mtp.0.main_proj", meta)) patched += 1;
    if (dw.get("mtp.0.main_norm.weight")) |t| {
        try expectShape1D(t, d);
        ds.main_norm = try ownCastEval(m, t, m.act);
        patched += 1;
    }
    if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.norm.weight", .{last}))) |t| {
        try expectShape1D(t, d);
        ds.norm = try ownCastEval(m, t, m.act);
        patched += 1;
    }
    if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.markov_head.embed.weight", .{last}))) |t| {
        try expectShape2D(t, m.vocab, rank);
        ds.markov_embed = try ownCastEval(m, t, m.act);
        patched += 1;
    }
    if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.markov_head.head.weight", .{last}))) |t| {
        try expectShape2D(t, m.vocab, rank);
        ds.markov_head = try ownCastEval(m, t, m.act);
        patched += 1;
    }
    if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.confidence_head.proj.weight", .{last}))) |t| {
        try expectShape2D(t, 1, d + rank);
        ds.conf = try ownCastEval(m, t, .float32);
        patched += 1;
    }

    // 2. Optional post-stage residual LoRA (`mtp.{last}.post_lora.{lora_a,lora_b}`)
    {
        var abuf: [192]u8 = undefined;
        var bbuf: [192]u8 = undefined;
        const akey = try std.fmt.bufPrint(&abuf, "mtp.{d}.post_lora.lora_a", .{last});
        const bkey = try std.fmt.bufPrint(&bbuf, "mtp.{d}.post_lora.lora_b", .{last});
        if (dw.get(akey)) |la| {
            const lb = dw.get(bkey) orelse return error.DsparkDeltaMissingTensor;
            const ash = mlx.getShape(la);
            const bsh = mlx.getShape(lb);
            if (ash.len != 2 or bsh.len != 2 or ash[0] != bsh[1] or ash[0] <= 0 or @as(usize, @intCast(ash[1])) != d or @as(usize, @intCast(bsh[0])) != d)
                return error.DsparkDeltaShape;
            const r: usize = @intCast(ash[0]);
            const scale: f32 = if (meta.lora_rank > 0) meta.lora_alpha / @as(f32, @floatFromInt(meta.lora_rank)) else 1.0 / @as(f32, @floatFromInt(r));
            ds.post_lora = .{
                .a = try ownCastEval(m, la, .float32),
                .b = try ownCastEval(m, lb, .float32),
                .scale = scale,
            };
            patched += 1;
        } else if (dw.get(bkey) != null) {
            return error.DsparkDeltaMissingTensor;
        }
    }

    // 3. Per-stage dense / LoRA overrides (frozen MXFP4 routed experts untouched)
    const whole: usize = if (m.tp) |t| t.size else 1;
    const heads = m.cfg.num_attention_heads * whole;
    const og = m.cfg.dsv4_o_groups * whole;
    const ol = m.cfg.dsv4_o_lora_rank;
    const wo_a_in = heads * m.cfg.head_dim / og;
    for (0..m.n_mtp) |si| {
        const ly = &m.layers[m.n_layers + si];
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn_norm.weight", .{si}))) |t| {
            try expectShape1D(t, d);
            ly.attn_norm = try ownCastEval(m, t, m.act);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn_norm.weight", .{si}))) |t| {
            try expectShape1D(t, d);
            ly.ffn_norm = try ownCastEval(m, t, m.act);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.q_norm.weight", .{si}))) |t| {
            try expectShape1D(t, m.cfg.dsv4_q_lora_rank);
            ly.q_norm = try ownCastEval(m, t, m.act);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.kv_norm.weight", .{si}))) |t| {
            try expectShape1D(t, m.cfg.head_dim);
            ly.kv_norm = try ownCastEval(m, t, m.act);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.attn_sink", .{si}))) |t| {
            try expectShape1D(t, heads);
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&r, t, &[_]c_int{ 1, ci(heads), 1 }, 3, m.s));
            defer _ = mlx.mlx_array_free(r);
            ly.sink = try ownCastEval(m, r, .float32);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.wo_a.weight", .{si}))) |t| {
            const sh = mlx.getShape(t);
            const ok3 = sh.len == 3 and sh[0] == ci(og) and sh[1] == ci(ol) and sh[2] == ci(wo_a_in);
            const ok2 = sh.len == 2 and sh[0] == ci(og * ol) and sh[1] == ci(wo_a_in);
            if (!ok3 and !ok2) return error.DsparkDeltaShape;
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&r, t, &[_]c_int{ ci(og), ci(ol), ci(wo_a_in) }, 3, m.s));
            defer _ = mlx.mlx_array_free(r);
            ly.wo_a = .{ .w = try ownCastEval(m, r, m.act) };
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.gate.weight", .{si}))) |t| {
            try expectShape2D(t, m.cfg.dsv41_dspark_experts, d);
            ly.gate_w = try ownCastEval(m, t, m.act);
            patched += 1;
        }
        if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.gate.bias", .{si}))) |t| {
            try expectShape1D(t, m.cfg.dsv41_dspark_experts);
            var r = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_reshape(&r, t, &[_]c_int{ 1, ci(m.cfg.dsv41_dspark_experts) }, 2, m.s));
            defer _ = mlx.mlx_array_free(r);
            ly.gate_bias = try ownCastEval(m, r, .float32);
            patched += 1;
        }
        if (try patchLin(m, &dw, &ly.wq_a, try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.wq_a", .{si}), meta)) patched += 1;
        if (try patchLin(m, &dw, &ly.wq_b, try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.wq_b", .{si}), meta)) patched += 1;
        if (try patchLin(m, &dw, &ly.wkv, try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.wkv", .{si}), meta)) patched += 1;
        if (try patchLin(m, &dw, &ly.wo_b, try std.fmt.bufPrint(&kbuf, "mtp.{d}.attn.wo_b", .{si}), meta)) patched += 1;

        // Shared experts: unfuse shared_gu when w1 or w3 is touched, then re-fuse MXFP8 so stagebw stays active!
        const has_w1 = dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w1.weight", .{si})) != null or
            dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w1.lora_a", .{si})) != null;
        const has_w3 = dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w3.weight", .{si})) != null or
            dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w3.lora_a", .{si})) != null;
        const was_mxfp8_gu = if (has_w1 or has_w3) try unfuseSharedGuIfNeeded(m, ly) else false;
        if (try patchLin(m, &dw, &ly.shared[0], try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w1", .{si}), meta)) patched += 1;
        if (try patchLin(m, &dw, &ly.shared[1], try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w3", .{si}), meta)) patched += 1;
        if (was_mxfp8_gu) try refuseSharedGuIfMxfp8(m, ly);
        if (try patchLin(m, &dw, &ly.shared[2], try std.fmt.bufPrint(&kbuf, "mtp.{d}.ffn.shared_experts.w2", .{si}), meta)) patched += 1;
    }

    // 4. Head architecture extension (`vanilla` or `gated`)
    ds.head_ext = .{ .kind = meta.head_kind };
    switch (meta.head_kind) {
        .vanilla => {},
        .gated => {
            const gw = dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.markov_head.gate_proj.weight", .{last})) orelse return error.DsparkDeltaMissingTensor;
            try expectShape2D(gw, rank, d);
            ds.head_ext.gate_w = try ownCastEval(m, gw, .float32);
            if (dw.get(try std.fmt.bufPrint(&kbuf, "mtp.{d}.markov_head.gate_proj.bias", .{last}))) |gb| {
                try expectShape1D(gb, rank);
                ds.head_ext.gate_b = try ownCastEval(m, gb, .float32);
            }
            patched += 1;
        },
    }

    ds.delta_loaded = true;
    log.info(
        "deepseek_v41: DSpark delta loaded from {s} (head={s}, base_block={d}, delta_block={d}, patched={d}, {d} KiB)\n",
        .{ path, @tagName(meta.head_kind), m.ds_block, meta.block_size, patched, meta.data_bytes >> 10 },
    );
}

/// Optional residual post-stage LoRA applied to `normed` `[N*B, D]` right before `m.head.apply`.
pub fn applyPostLora(sc: *Scope, ds: *const dsv41.DsparkW, normed: A, act: mlx.mlx_dtype) !A {
    if (ds.post_lora.a.ctx == null) return normed;
    const nf = try sc.astype(normed, .float32);
    const z = try sc.matmul(nf, try sc.t2(ds.post_lora.a));
    const delta = try sc.mul(try sc.matmul(z, try sc.t2(ds.post_lora.b)), try sc.f(ds.post_lora.scale));
    return sc.astype(try sc.add(nf, delta), act);
}

/// Runs the Milestone 4 winning context-gated Markov head (`head_type = "gated"`) in `draftGraph`:
///   `g_all = 1 + tanh(flat_f32 @ gate_w^T + gate_b)`   `[N, B, rank]`
///   for slot `k in 0..B`:
///     `eff_k  = markov_embed[cur] * g_all[:, k, :]`     `[N, rank]`
///     `bias_k = eff_k.astype(act) @ markov_head^T`      `[N, vocab]` (no per-round f32 copy of markov_head!)
///     `row_k  = logits[:, k, :] + bias_k`
///     `conf_k = [flat_f32[:, k, :], eff_k] @ conf^T`    `[N, 1]`
///     `cur    = argmax(row_k, -1)`
/// Returns `{ ids [N, B] i32, confs [N, B] f32 (or ids when !want_conf), rows_all }`.
pub fn runGatedHead(
    sc: *Scope,
    m: *const dsv41.Dsv41Model,
    ds: *const dsv41.DsparkW,
    logits: A,
    flat: A,
    cur0: A,
    N: usize,
    B: usize,
    want_conf: bool,
    keep_logits: bool,
) ![3]A {
    const d = m.cfg.hidden_size;
    const ext = &ds.head_ext;
    const hout_f = try sc.reshape(try sc.astype(flat, .float32), &.{ ci(N), ci(B), ci(d) });

    var pre_t = try sc.matmul(hout_f, try sc.t2(ext.gate_w));
    if (ext.gate_b.ctx != null) pre_t = try sc.add(pre_t, ext.gate_b);
    const g_all = try sc.add(try sc.f(1.0), try sc.op1(mlx.mlx_tanh, pre_t));
    // Keep `markov_head` in `m.act` (bf16 on served 512, f32 in f32 tests) — matches stock `draftGraph`
    // with zero 132 MB per-round f32 upcast and bit-identical zero-init parity!
    const mh_t = try sc.t2(ds.markov_head);

    var cur = cur0;
    var toks: [16]A = undefined;
    var confs: [16]A = undefined;
    var rows_k: [16]A = undefined;
    for (0..B) |k| {
        const e = try sc.astype(try sc.take(ds.markov_embed, cur, 0), .float32); // [N, rank]
        const gk = try sc.reshape(try sc.slice(g_all, 1, k, k + 1), &.{ ci(N), -1 }); // [N, rank]
        const eff = try sc.mul(e, gk);
        const bias = try sc.astype(try sc.matmul(try sc.astype(eff, m.act), mh_t), .float32);
        const row = try sc.add(try sc.reshape(try sc.slice(logits, 1, k, k + 1), &.{ ci(N), -1 }), bias);
        rows_k[k] = row;
        if (want_conf) {
            const hk = try sc.reshape(try sc.slice(hout_f, 1, k, k + 1), &.{ ci(N), ci(d) });
            confs[k] = try sc.matmul(try sc.concat(&.{ hk, eff }, -1), try sc.t2(ds.conf));
        }
        cur = try sc.astype(try sc.argmax(row, -1), .int32);
        toks[k] = cur;
    }
    const all = try sc.stack(toks[0..B], 1);
    const rows_all = if (keep_logits) try sc.stack(rows_k[0..B], 1) else all;
    return .{ all, if (want_conf) try sc.astype(try sc.concat(confs[0..B], -1), .float32) else all, rows_all };
}
