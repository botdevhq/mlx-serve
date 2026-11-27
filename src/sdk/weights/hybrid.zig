//! The hybrid pack (version 1): every routed expert of DeepSeek-V4.1 resident in one of up to three banks per
//! routed layer: a hot bank of native MXFP4 experts (rows of the base pack's stacked tensors) and one or two cold
//! banks (raw ggml blocks or MLX affine, `hybrid/cold-LNN.safetensors`). `hybrid.json` maps each (layer, expert) to
//! (bank, row). This file is the pure part: the manifest's rules, a safetensors header reader, the byte ranges of a
//! native expert in the base shards, the host split of routed pairs by bank, and the use counter's file format. No
//! MLX, no file system: the plugin (`plugins/deepseek_v41`) does the I/O and builds the arrays.
//!
//! Two layouts share the manifest (`format`): `twig-hybrid-overlay`, the hot rows read out of the base pack's stacked
//! 384-expert tensors (the base files cloned into the pack), and `twig-hybrid-pack`, a standalone pack whose trunk
//! shards hold no trunk routed experts and whose hot bank of layer `l` is its own file `hybrid/hot-LNN.safetensors`
//! (`layers.{l}.ffn.hot.{w1|w3|w2}.{weight|scales}`, `[n_hot, out, cols]`, row `r` = `banks[0].experts[r]`, DeepSeek's
//! MXFP4 bytes unchanged). The banks the engine builds from either are the same bytes.

const std = @import("std");

pub const max_banks = 3;
pub const manifest_name = "hybrid.json";
/// The manifest's `format` for hot rows out of the base pack's shards, and for a standalone pack with hot files.
pub const format_overlay = "twig-hybrid-overlay";
pub const format_standalone = "twig-hybrid-pack";
/// A manifest larger than this is refused unread.
pub const max_manifest_bytes: usize = 64 << 20;
/// A safetensors header larger than this is refused.
pub const max_header_bytes: u64 = 64 << 20;

/// The three projections of a routed expert, in the pack's names: gate, up, down.
pub const proj_names = [3][]const u8{ "w1", "w3", "w2" };

/// ggml types a cold bank may hold (FORMAT.md 2.1), with their ggml ids.
pub const GgmlType = enum(u8) {
    iq2_xxs = 16,
    iq2_xs = 17,
    iq3_xxs = 18,
    iq3_s = 21,
    iq2_s = 22,
    mxfp4 = 39,

    pub fn blockValues(t: GgmlType) u32 {
        return if (t == .mxfp4) 32 else 256;
    }
    pub fn blockBytes(t: GgmlType) u32 {
        return switch (t) {
            .iq2_xxs => 66,
            .iq2_xs => 74,
            .iq3_xxs => 98,
            .iq3_s => 110,
            .iq2_s => 82,
            .mxfp4 => 17,
        };
    }
    pub fn fromName(s: []const u8) ?GgmlType {
        const names = [_]struct { []const u8, GgmlType }{ .{ "IQ2_XXS", .iq2_xxs }, .{ "IQ2_XS", .iq2_xs }, .{ "IQ3_XXS", .iq3_xxs }, .{ "IQ3_S", .iq3_s }, .{ "IQ2_S", .iq2_s }, .{ "MXFP4", .mxfp4 } };
        for (names) |n| if (std.mem.eql(u8, n[0], s)) return n[1];
        return null;
    }
};

pub const Affine = struct { bits: [3]u8, group: [3]u16 };

pub const Encoding = union(enum) {
    /// The hot bank: DeepSeek's MXFP4 (U32 codes, U8 E8M0 scales per 32), rows of the base pack.
    mxfp4,
    ggml: [3]GgmlType,
    affine: Affine,

    pub fn eql(a: Encoding, b: Encoding) bool {
        return switch (a) {
            .mxfp4 => b == .mxfp4,
            .ggml => |x| b == .ggml and std.mem.eql(GgmlType, &x, &b.ggml),
            .affine => |x| b == .affine and std.mem.eql(u8, &x.bits, &b.affine.bits) and std.mem.eql(u16, &x.group, &b.affine.group),
        };
    }
};

/// Model geometry the manifest must match.
pub const Geometry = struct { n_layers: u32, n_experts: u32, hidden: u32, inter: u32 };

pub const Dtype = enum { U8, U32, BF16 };
/// One stacked tensor of a bank: `[rows, out, cols]`.
pub const TensorSpec = struct { part: []const u8, dtype: Dtype, out: u64, cols: u64 };

/// The `[out, in]` of projection `p` (0 gate, 1 up, 2 down).
pub fn projShape(g: Geometry, p: usize) [2]u64 {
    return if (p == 2) .{ g.hidden, g.inter } else .{ g.inter, g.hidden };
}

/// The tensors of projection `p` in a bank of encoding `enc` (FORMAT.md 2 and 5), canonical order.
pub fn tensorSpecs(enc: Encoding, g: Geometry, p: usize, out: *[3]TensorSpec) []const TensorSpec {
    const sh = projShape(g, p);
    switch (enc) {
        .mxfp4 => {
            out[0] = .{ .part = "weight", .dtype = .U32, .out = sh[0], .cols = sh[1] / 8 };
            out[1] = .{ .part = "scales", .dtype = .U8, .out = sh[0], .cols = sh[1] / 32 };
            return out[0..2];
        },
        .ggml => |t| {
            out[0] = .{ .part = "weight", .dtype = .U8, .out = sh[0], .cols = sh[1] / t[p].blockValues() * t[p].blockBytes() };
            return out[0..1];
        },
        .affine => |a| {
            out[0] = .{ .part = "weight", .dtype = .U32, .out = sh[0], .cols = sh[1] * a.bits[p] / 32 };
            out[1] = .{ .part = "scales", .dtype = .BF16, .out = sh[0], .cols = sh[1] / a.group[p] };
            out[2] = .{ .part = "biases", .dtype = .BF16, .out = sh[0], .cols = sh[1] / a.group[p] };
            return out[0..3];
        },
    }
}

pub fn dtypeBytes(d: Dtype) u64 {
    return switch (d) {
        .U8 => 1,
        .U32 => 4,
        .BF16 => 2,
    };
}

/// Bytes of one expert (three projections) in `enc`.
pub fn expertBytes(enc: Encoding, g: Geometry) u64 {
    var n: u64 = 0;
    for (0..3) |p| {
        var buf: [3]TensorSpec = undefined;
        for (tensorSpecs(enc, g, p, &buf)) |t| n += t.out * t.cols * dtypeBytes(t.dtype);
    }
    return n;
}

/// One bank of one layer: its encoding and, per row, the expert it holds.
pub const BankPlan = struct {
    hot: bool,
    enc: Encoding,
    experts: []const u16,
};

pub const LayerPlan = struct {
    banks: [max_banks]?BankPlan = @splat(null),
    /// Per expert: `bank << 24 | row`.
    slot: []const u32,
    /// The size of the layer's cold file (`files`), 0 without cold banks: the loader refuses a file of another size
    /// before reading it.
    cold_file_bytes: u64 = 0,
    /// A standalone pack's hot file size (`files`), 0 when the hot bank is empty or the rows come from the base shards.
    hot_file_bytes: u64 = 0,

    pub fn bankOf(l: *const LayerPlan, e: usize) u32 {
        return l.slot[e] >> 24;
    }
    pub fn rowOf(l: *const LayerPlan, e: usize) u32 {
        return l.slot[e] & 0xFFFFFF;
    }
};

pub const Error = error{
    HybridJson,
    HybridFormat,
    HybridGeometry,
    HybridBanks,
    HybridEncoding,
    HybridPartition,
    HybridReserved,
    OutOfMemory,
};

pub const Manifest = struct {
    arena: std.heap.ArenaAllocator,
    geo: Geometry,
    layers: []LayerPlan,
    /// `twig-hybrid-pack`: the hot rows come from `hybrid/hot-LNN.safetensors`, not from the base shards.
    standalone: bool = false,
    /// What the refusal was about (static text), set on a parse error.
    why: []const u8 = "",

    pub fn deinit(m: *Manifest) void {
        m.arena.deinit();
    }

    pub fn hotCount(m: *const Manifest) u64 {
        var n: u64 = 0;
        for (m.layers) |l| if (l.banks[0]) |b| {
            n += b.experts.len;
        };
        return n;
    }

    /// Bytes the banks hold resident (hot rows plus cold rows).
    pub fn residentBytes(m: *const Manifest) struct { hot: u64, cold: u64 } {
        var hot: u64 = 0;
        var cold: u64 = 0;
        for (m.layers) |l| for (l.banks) |maybe| if (maybe) |b| {
            const n = b.experts.len * expertBytes(b.enc, m.geo);
            if (b.hot) hot += n else cold += n;
        };
        return .{ .hot = hot, .cold = cold };
    }

    pub fn maxBanks(m: *const Manifest) u32 {
        var n: u32 = 0;
        for (m.layers) |l| {
            var k: u32 = 0;
            for (l.banks) |b| k += @intFromBool(b != null);
            n = @max(n, k);
        }
        return n;
    }
};

/// Parses and checks `hybrid.json` (FORMAT.md section 5) against `geo`. On error, `why.*` names the rule.
pub fn parseManifest(gpa: std.mem.Allocator, bytes: []const u8, geo: Geometry, why: *[]const u8) Error!Manifest {
    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    if (bytes.len > max_manifest_bytes) return fail(why, "manifest too large", error.HybridJson);
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, bytes, .{}) catch return fail(why, "not JSON", error.HybridJson);
    if (root != .object) return fail(why, "not an object", error.HybridJson);
    const o = root.object;
    const standalone = strIs(o.get("format"), format_standalone);
    if (!(standalone or strIs(o.get("format"), format_overlay)) or intOf(o.get("version")) != 1) return fail(why, "format/version", error.HybridFormat);
    if (intOf(o.get("n_layers")) != geo.n_layers or intOf(o.get("n_experts")) != geo.n_experts or
        intOf(o.get("hidden")) != geo.hidden or intOf(o.get("inter")) != geo.inter)
        return fail(why, "geometry differs from the model's", error.HybridGeometry);
    if (geo.n_experts == 0 or geo.n_experts > 1 << 16) return fail(why, "expert count", error.HybridGeometry);
    const layers_v = o.get("layer") orelse return fail(why, "no layer list", error.HybridFormat);
    if (layers_v != .array or layers_v.array.items.len != geo.n_layers) return fail(why, "layer list length", error.HybridFormat);
    const layers = try a.alloc(LayerPlan, geo.n_layers);
    for (layers_v.array.items, layers) |lv, *lp| {
        if (lv != .object) return fail(why, "layer entry", error.HybridFormat);
        const banks_v = lv.object.get("banks") orelse return fail(why, "layer without banks", error.HybridBanks);
        if (banks_v != .array or banks_v.array.items.len < 1 or banks_v.array.items.len > max_banks) return fail(why, "1..3 banks a layer", error.HybridBanks);
        const slot = try a.alloc(u32, geo.n_experts);
        @memset(slot, std.math.maxInt(u32));
        lp.* = .{ .slot = slot };
        for (banks_v.array.items, 0..) |bv, b| {
            if (bv != .object) return fail(why, "bank entry", error.HybridBanks);
            const bo = bv.object;
            if (bo.get("free_rows") != null or bo.get("generation") != null) return fail(why, "reserved field (not v1)", error.HybridReserved);
            const hot = b == 0;
            if (!strIs(bo.get("kind"), if (hot) "hot" else "cold")) return fail(why, "bank 0 hot, the others cold", error.HybridBanks);
            const enc = try encodingOf(bo, hot, why);
            const ex_v = bo.get("experts") orelse return fail(why, "bank without experts", error.HybridBanks);
            if (ex_v != .array) return fail(why, "experts list", error.HybridBanks);
            if (!hot and ex_v.array.items.len == 0) return fail(why, "an empty cold bank", error.HybridBanks);
            if (!hot) {
                const hv = bo.get("expert_sha256") orelse return fail(why, "cold bank without expert_sha256", error.HybridBanks);
                if (hv != .array or hv.array.items.len != ex_v.array.items.len) return fail(why, "expert_sha256 length", error.HybridBanks);
            }
            const ex = try a.alloc(u16, ex_v.array.items.len);
            for (ex_v.array.items, ex, 0..) |ev, *d, r| {
                const e = intOf(ev);
                if (e < 0 or e >= geo.n_experts) return fail(why, "expert id out of range", error.HybridPartition);
                if (slot[@intCast(e)] != std.math.maxInt(u32)) return fail(why, "an expert in two places", error.HybridPartition);
                slot[@intCast(e)] = @as(u32, @intCast(b)) << 24 | @as(u32, @intCast(r));
                d.* = @intCast(e);
            }
            if (b > 1) for (lp.banks[1..b]) |prev| if (prev) |p| if (p.enc.eql(enc)) return fail(why, "two cold banks with one encoding", error.HybridEncoding);
            lp.banks[b] = .{ .hot = hot, .enc = enc, .experts = ex };
        }
        for (slot) |s| if (s == std.math.maxInt(u32)) return fail(why, "an expert in no bank", error.HybridPartition);
    }
    // Every cold file's size (FORMAT.md 5 `files`), so a truncated or swapped file is refused before it is read.
    const files_v = o.get("files");
    for (layers, 0..) |*lp, l| if (lp.banks[1] != null) {
        var nb: [64]u8 = undefined;
        const name = coldFileName(&nb, l) catch return fail(why, "layer index", error.HybridFormat);
        const fv = (if (files_v) |f| (if (f == .object) f.object.get(name) else null) else null) orelse return fail(why, "a cold file not in files", error.HybridFormat);
        if (fv != .object) return fail(why, "files entry", error.HybridFormat);
        const nbytes = intOf(fv.object.get("bytes"));
        if (nbytes <= 8) return fail(why, "a cold file's bytes", error.HybridFormat);
        lp.cold_file_bytes = @intCast(nbytes);
    };
    // A standalone pack: every non-empty hot bank's file and size, refused like a cold file's before it is read.
    if (standalone) for (layers, 0..) |*lp, l| if (lp.banks[0].?.experts.len > 0) {
        var nb: [64]u8 = undefined;
        const name = hotFileName(&nb, l) catch return fail(why, "layer index", error.HybridFormat);
        const fv = (if (files_v) |f| (if (f == .object) f.object.get(name) else null) else null) orelse return fail(why, "a hot file not in files", error.HybridFormat);
        if (fv != .object) return fail(why, "files entry", error.HybridFormat);
        const nbytes = intOf(fv.object.get("bytes"));
        if (nbytes <= 8) return fail(why, "a hot file's bytes", error.HybridFormat);
        lp.hot_file_bytes = @intCast(nbytes);
    };
    return .{ .arena = arena, .geo = geo, .layers = layers, .standalone = standalone };
}

fn fail(why: *[]const u8, msg: []const u8, e: Error) Error {
    why.* = msg;
    return e;
}

fn strIs(v: ?std.json.Value, s: []const u8) bool {
    const x = v orelse return false;
    return x == .string and std.mem.eql(u8, x.string, s);
}

fn intOf(v: ?std.json.Value) i64 {
    const x = v orelse return -1;
    return if (x == .integer) x.integer else -1;
}

fn encodingOf(bo: std.json.ObjectMap, hot: bool, why: *[]const u8) Error!Encoding {
    const enc = bo.get("encoding") orelse return fail(why, "bank without encoding", error.HybridEncoding);
    if (hot) {
        if (!strIs(enc, "mxfp4")) return fail(why, "the hot bank is mxfp4", error.HybridEncoding);
        return .mxfp4;
    }
    if (strIs(enc, "ggml")) {
        const tv = bo.get("types") orelse return fail(why, "ggml bank without types", error.HybridEncoding);
        if (tv != .object) return fail(why, "types", error.HybridEncoding);
        var t: [3]GgmlType = undefined;
        for (proj_names, &t) |p, *d| {
            const s = tv.object.get(p) orelse return fail(why, "types needs w1, w3, w2", error.HybridEncoding);
            if (s != .string) return fail(why, "type name", error.HybridEncoding);
            d.* = GgmlType.fromName(s.string) orelse return fail(why, "ggml type not allowed", error.HybridEncoding);
        }
        if (t[0] != t[1]) return fail(why, "gate and up share a ggml type", error.HybridEncoding);
        return .{ .ggml = t };
    }
    if (strIs(enc, "affine")) {
        const bv = bo.get("bits") orelse return fail(why, "affine bank without bits", error.HybridEncoding);
        const gv = bo.get("group") orelse return fail(why, "affine bank without group", error.HybridEncoding);
        if (bv != .object or gv != .object) return fail(why, "bits/group", error.HybridEncoding);
        var af: Affine = undefined;
        for (proj_names, 0..) |p, i| {
            const bits = intOf(bv.object.get(p));
            const grp = intOf(gv.object.get(p));
            if (bits != 2 and bits != 3 and bits != 4) return fail(why, "affine bits 2, 3 or 4", error.HybridEncoding);
            if (grp != 32 and grp != 64 and grp != 128) return fail(why, "affine group 32, 64 or 128", error.HybridEncoding);
            af.bits[i] = @intCast(bits);
            af.group[i] = @intCast(grp);
        }
        if (af.bits[0] != af.bits[1] or af.group[0] != af.group[1]) return fail(why, "gate and up share bits and group", error.HybridEncoding);
        return .{ .affine = af };
    }
    return fail(why, "unknown encoding", error.HybridEncoding);
}

// ── routed pairs by bank ─────────────────────────────────────────────────

/// Each routed pair's bank and row in layer `l` (prompt calls: the ids are on the host for the split).
pub fn splitHost(l: *const LayerPlan, ids: []const u32, kind: []u8, row: []u32) error{HybridRoute}!void {
    std.debug.assert(kind.len == ids.len and row.len == ids.len);
    for (ids, kind, row) |e, *k, *r| {
        if (e >= l.slot.len) return error.HybridRoute;
        const s = l.slot[e];
        k.* = @intCast(s >> 24);
        r.* = s & 0xFFFFFF;
    }
}

/// The device tables of layer `l`: `bank_of[e]`, and per bank `row_of[b][e]` (0 where `e` is in another bank; the
/// device split masks those pairs and points them at a row the bank already reads).
pub fn deviceTables(l: *const LayerPlan, bank_of: []u32, row_of: *[max_banks][]u32) void {
    for (row_of) |r| @memset(r, 0);
    for (l.slot, 0..) |s, e| {
        const b = s >> 24;
        bank_of[e] = b;
        row_of[b][e] = s & 0xFFFFFF;
    }
}

// ── safetensors headers ──────────────────────────────────────────────────

pub const StTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const u64,
    /// Absolute byte offsets in the file.
    start: u64,
    end: u64,
};

/// The tensors of one safetensors file from its first bytes: `prefix` holds at least the 8-byte length and the header
/// (`headerLen` says how many bytes that is). Offsets are checked against `file_size`.
pub fn headerLen(prefix: []const u8) error{HybridSafetensors}!u64 {
    if (prefix.len < 8) return error.HybridSafetensors;
    const n = std.mem.readInt(u64, prefix[0..8], .little);
    if (n == 0 or n > max_header_bytes) return error.HybridSafetensors;
    return 8 + n;
}

pub fn parseHeader(a: std.mem.Allocator, prefix: []const u8, file_size: u64) error{ HybridSafetensors, OutOfMemory }![]StTensor {
    const total = try headerLen(prefix);
    if (prefix.len < total or total > file_size) return error.HybridSafetensors;
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, prefix[8..@intCast(total)], .{}) catch return error.HybridSafetensors;
    if (root != .object) return error.HybridSafetensors;
    var out: std.ArrayList(StTensor) = .empty;
    var it = root.object.iterator();
    while (it.next()) |kv| {
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
        const v = kv.value_ptr.*;
        if (v != .object) return error.HybridSafetensors;
        const dt = v.object.get("dtype") orelse return error.HybridSafetensors;
        const sh = v.object.get("shape") orelse return error.HybridSafetensors;
        const off = v.object.get("data_offsets") orelse return error.HybridSafetensors;
        if (dt != .string or sh != .array or off != .array or off.array.items.len != 2) return error.HybridSafetensors;
        const shape = try a.alloc(u64, sh.array.items.len);
        var elems: u64 = 1;
        for (sh.array.items, shape) |x, *d| {
            if (x != .integer or x.integer < 0) return error.HybridSafetensors;
            d.* = @intCast(x.integer);
            elems = std.math.mul(u64, elems, d.*) catch return error.HybridSafetensors;
        }
        const lo = off.array.items[0];
        const hi = off.array.items[1];
        if (lo != .integer or hi != .integer or lo.integer < 0 or hi.integer < lo.integer) return error.HybridSafetensors;
        const start = total + @as(u64, @intCast(lo.integer));
        const end = total + @as(u64, @intCast(hi.integer));
        if (end > file_size) return error.HybridSafetensors;
        const size = dtypeSize(dt.string) orelse return error.HybridSafetensors;
        const bytes = std.math.mul(u64, elems, size) catch return error.HybridSafetensors;
        if (bytes != end - start) return error.HybridSafetensors;
        try out.append(a, .{ .name = kv.key_ptr.*, .dtype = dt.string, .shape = shape, .start = start, .end = end });
    }
    return out.items;
}

fn dtypeSize(s: []const u8) ?u64 {
    const t = [_]struct { []const u8, u64 }{ .{ "U8", 1 }, .{ "I8", 1 }, .{ "BOOL", 1 }, .{ "U16", 2 }, .{ "I16", 2 }, .{ "F16", 2 }, .{ "BF16", 2 }, .{ "U32", 4 }, .{ "I32", 4 }, .{ "F32", 4 }, .{ "U64", 8 }, .{ "I64", 8 }, .{ "F64", 8 } };
    for (t) |x| if (std.mem.eql(u8, x[0], s)) return x[1];
    return null;
}

pub fn findTensor(ts: []const StTensor, name: []const u8) ?StTensor {
    for (ts) |t| if (std.mem.eql(u8, t.name, name)) return t;
    return null;
}

/// One part of a native expert in the base pack: `len` bytes at `offset` of the file that holds the stacked tensor.
pub const Range = struct { offset: u64, len: u64 };

/// Expert `e`'s rows of a stacked base tensor `[n_experts, out, cols]` of `dtype`, after checking the tensor is the
/// hot bank's layout (MXFP4: weight U32 `[n, out, in/8]`, scales U8 `[n, out, in/32]`).
pub const HotPart = enum { weight, scales };

pub fn hotRange(t: StTensor, g: Geometry, p: usize, part: HotPart, e: u32) error{HybridBase}!Range {
    return hotRangeIn(t, g, p, part, g.n_experts, e);
}

/// Row `r` of a stacked MXFP4 tensor of `rows` rows (`hotRange`'s check with `rows` for the expert count): a base
/// tensor has `n_experts` rows, a standalone pack's hot tensor the bank's.
pub fn hotRangeIn(t: StTensor, g: Geometry, p: usize, part: HotPart, rows: u64, r: u64) error{HybridBase}!Range {
    const sh = projShape(g, p);
    const want_dt: []const u8 = if (part == .weight) "U32" else "U8";
    const cols: u64 = if (part == .weight) sh[1] / 8 else sh[1] / 32;
    const elem: u64 = if (part == .weight) 4 else 1;
    if (!std.mem.eql(u8, t.dtype, want_dt) or t.shape.len != 3 or t.shape[0] != rows or t.shape[1] != sh[0] or t.shape[2] != cols) return error.HybridBase;
    if (r >= rows) return error.HybridBase;
    const one = sh[0] * cols * elem;
    if (t.end - t.start != one * rows) return error.HybridBase;
    return .{ .offset = t.start + r * one, .len = one };
}

/// The base pack's name of a hot tensor: `language_model.layers.{l}.ffn.experts.{w1|w3|w2}.{weight|scales}`.
pub fn baseName(buf: []u8, layer: usize, p: usize, scales: bool) ![]const u8 {
    return std.fmt.bufPrint(buf, "language_model.layers.{d}.ffn.experts.{s}.{s}", .{ layer, proj_names[p], if (scales) "scales" else "weight" });
}

/// Layer `l`'s hot file in a standalone pack, relative to the pack: `hybrid/hot-LNN.safetensors`.
pub fn hotFileName(buf: []u8, l: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "hybrid/hot-L{d:0>2}.safetensors", .{l});
}

/// A standalone pack's hot tensor: `layers.{l}.ffn.hot.{w1|w3|w2}.{weight|scales}`.
pub fn hotName(buf: []u8, layer: usize, p: usize, scales: bool) ![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.ffn.hot.{s}.{s}", .{ layer, proj_names[p], if (scales) "scales" else "weight" });
}

/// Checks a standalone pack's hot file (`ts`, from its header) against layer `l`'s hot bank: exactly the six tensors
/// `hotName` names, weight U32 `[n_hot, out, in/8]` and scales U8 `[n_hot, out, in/32]`, data ending at `file_size`.
/// On error `why` names the tensor or the rule.
pub fn checkHotHeader(ts: []const StTensor, lp: *const LayerPlan, geo: Geometry, l: usize, file_size: u64, why: *[]const u8, name_buf: []u8) error{HybridHotFile}!void {
    const n = lp.banks[0].?.experts.len;
    var last: u64 = 0;
    for (0..3) |p| for (0..2) |k| {
        const name = hotName(name_buf, l, p, k == 1) catch return failHot(why, "tensor name");
        const t = findTensor(ts, name) orelse {
            why.* = name;
            return error.HybridHotFile;
        };
        _ = hotRangeIn(t, geo, p, if (k == 1) .scales else .weight, n, 0) catch {
            why.* = name;
            return error.HybridHotFile;
        };
        last = @max(last, t.end);
    };
    if (ts.len != 6) return failHot(why, "tensors the hot bank does not name");
    if (last != file_size) return failHot(why, "data does not end at the file's end");
}

fn failHot(why: *[]const u8, msg: []const u8) error{HybridHotFile} {
    why.* = msg;
    return error.HybridHotFile;
}

/// Layer `l`'s cold file, relative to the pack: `hybrid/cold-LNN.safetensors`.
pub fn coldFileName(buf: []u8, l: usize) ![]const u8 {
    return std.fmt.bufPrint(buf, "hybrid/cold-L{d:0>2}.safetensors", .{l});
}

/// Checks a cold file's tensors (`ts`, from its header) against layer `l`'s cold banks: exactly the tensors their
/// specs name (FORMAT.md 2), each of its dtype and shape `[rows, out, cols]`. Anything else refuses the file: the
/// loader puts a file's tensors in the model's weights map, so a cold file must not carry weights that another part of
/// the model (the DSpark stages, Engram) would take for its own. On error `why` names the tensor or the rule.
pub fn checkColdHeader(ts: []const StTensor, lp: *const LayerPlan, geo: Geometry, l: usize, why: *[]const u8, name_buf: []u8) error{HybridColdFile}!void {
    var expected: usize = 0;
    for (lp.banks[1..], 1..) |maybe, b| if (maybe) |bk| for (0..3) |p| {
        var specs: [3]TensorSpec = undefined;
        for (tensorSpecs(bk.enc, geo, p, &specs)) |sp| {
            const name = coldName(name_buf, l, b, p, sp.part) catch return failCold(why, "tensor name");
            expected += 1;
            const t = findTensor(ts, name) orelse {
                why.* = name;
                return error.HybridColdFile;
            };
            if (!std.mem.eql(u8, t.dtype, @tagName(sp.dtype)) or t.shape.len != 3 or t.shape[0] != bk.experts.len or t.shape[1] != sp.out or t.shape[2] != sp.cols) {
                why.* = name;
                return error.HybridColdFile;
            }
        }
    };
    if (ts.len != expected) return failCold(why, "tensors the cold banks do not name");
}

fn failCold(why: *[]const u8, msg: []const u8) error{HybridColdFile} {
    why.* = msg;
    return error.HybridColdFile;
}

/// A cold bank tensor's name in `hybrid/cold-LNN.safetensors`: `layers.{l}.ffn.cold{b}.{w1|w3|w2}.{part}`.
pub fn coldName(buf: []u8, layer: usize, bank: usize, p: usize, part: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "layers.{d}.ffn.cold{d}.{s}.{s}", .{ layer, bank, proj_names[p], part });
}

// ── expert use ───────────────────────────────────────────────────────────

/// Per (layer, expert): routed picks, and the picks a cold bank served. File: "MXHYB001", u32 layers, u32 experts,
/// u64 picks [layers x experts], u64 cold [layers x experts], little-endian (the stream patch's "MXSTATS1" layout).
pub const Usage = struct {
    n_layers: u32,
    n_experts: u32,
    /// picks, then cold picks.
    counts: []u64,

    pub const magic = "MXHYB001";

    pub fn init(a: std.mem.Allocator, n_layers: u32, n_experts: u32) !Usage {
        const c = try a.alloc(u64, 2 * @as(usize, n_layers) * n_experts);
        @memset(c, 0);
        return .{ .n_layers = n_layers, .n_experts = n_experts, .counts = c };
    }

    pub fn deinit(u: *Usage, a: std.mem.Allocator) void {
        a.free(u.counts);
    }

    pub fn fileBytes(u: *const Usage) usize {
        return 16 + 8 * u.counts.len;
    }

    /// Adds a previous file's counts; false (and nothing added) when it is not a file of this geometry.
    pub fn load(u: *Usage, raw: []const u8) bool {
        if (raw.len != u.fileBytes() or !std.mem.eql(u8, raw[0..8], magic) or std.mem.readInt(u32, raw[8..12], .little) != u.n_layers or
            std.mem.readInt(u32, raw[12..16], .little) != u.n_experts) return false;
        for (u.counts, 0..) |*c, i| c.* +%= std.mem.readInt(u64, raw[16 + 8 * i ..][0..8], .little);
        return true;
    }

    pub fn encode(u: *const Usage, buf: []u8) void {
        std.debug.assert(buf.len == u.fileBytes());
        @memcpy(buf[0..8], magic);
        std.mem.writeInt(u32, buf[8..12], u.n_layers, .little);
        std.mem.writeInt(u32, buf[12..16], u.n_experts, .little);
        for (u.counts, 0..) |c, i| std.mem.writeInt(u64, buf[16 + 8 * i ..][0..8], c, .little);
    }

    /// Layer `layer`'s routed ids (host) under plan `l`.
    pub fn note(u: *Usage, l: *const LayerPlan, layer: u32, ids: []const u32) void {
        const base = @as(usize, layer) * u.n_experts;
        const cold = u.counts.len / 2;
        for (ids) |e| if (e < u.n_experts) {
            u.counts[base + e] += 1;
            if (l.slot[e] >> 24 != 0) u.counts[cold + base + e] += 1;
        };
    }

    /// Layer `layer`'s per-expert pick counts (a device counter read back).
    pub fn addCounts(u: *Usage, l: *const LayerPlan, layer: u32, per_expert: []const u32) void {
        const base = @as(usize, layer) * u.n_experts;
        const cold = u.counts.len / 2;
        for (per_expert, 0..) |n, e| {
            u.counts[base + e] += n;
            if (l.slot[e] >> 24 != 0) u.counts[cold + base + e] += n;
        }
    }
};
