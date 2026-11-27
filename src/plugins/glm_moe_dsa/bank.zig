//! GLM-5.3's affine expert bank: the pack's `experts.bin` and its `expert-manifest-affine-v1.json` (the contract the
//! `scripts/glm53_pack.py affine` writes) as a bank module for the expert stream (`sdk_ext.expert.assertBank`).
//! One record = one routed expert of one MoE layer: nine segments in the source tensors' bytes, gate / up / down each
//! `weight` U32 `[out, in * bits / 32]`, `scales` and `biases` BF16 `[out, in / 64]`; the gate/up span is the first six.
//! Every rule runs once in `Bank.open`, which also opens the sidecar the read pool reads through; a mismatch refuses
//! the whole bank by name. The slot arrays bind to MLX's own `gather_qmm` (`sdk_ext.quant.GatherQmm`).
//!
//! A snapshot bank (`snapshot_format`, `scripts/glm53_pack.py snapshot`) has the same records and no experts.bin: its
//! manifest names an MLX snapshot's shards, and the sidecar is an extent file over them (`expert_io.ExtentFile`), the
//! segment of expert e in the stacked tensor `[n_experts, out, in]` at its place in record e. `open` checks every
//! tensor against its shard's own header; the manifest alone is never trusted for an offset.

const std = @import("std");
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const sdk_ext = @import("rt/streamed/sdk_ext.zig");
const expert_io = sdk_ext.expert.io;
const bank_file = sdk_ext.expert.bank_file;
const quant = sdk_ext.quant;
const glm = @import("glm_moe_dsa.zig");
const env = @import("mlx_host").env;
const checkpoint = @import("rt/streamed/checkpoint.zig");

pub const format = "mlx-stream-expert-manifest-affine-v1";
pub const snapshot_format = "mlx-stream-expert-manifest-affine-snapshot-v1";
pub const manifest_file = "expert-manifest-affine-v1.json";
/// The most leading `..` of a snapshot bank's `snapshot.dir`: the snapshot lies under the pack directory's
/// grandparent (the kit keeps `models/glm53/<pack>` beside `models/<org>/<repo>`), never above it.
pub const snapshot_max_up = 2;
pub const record_alignment: u64 = 4096;

// ── the bank contract (`sdk_ext.expert.assertBank`) ──

pub const Component = enum(u8) {
    gate_weight,
    gate_scales,
    gate_biases,
    up_weight,
    up_scales,
    up_biases,
    down_weight,
    down_scales,
    down_biases,

    /// The manifest's component name.
    pub fn name(c: Component) []const u8 {
        return names[@intFromEnum(c)];
    }

    const names = [_][]const u8{ "gate.weight", "gate.scales", "gate.biases", "up.weight", "up.scales", "up.biases", "down.weight", "down.scales", "down.biases" };
};
pub const n_components = 9;
pub const gu_components = 6;
pub const Records = expert_io.Records(n_components, gu_components);
pub const routed_top_k = glm.routed_top_k;

pub const Dtype = enum { U32, BF16 };

pub fn mlxDtype(d: Dtype) mlx.mlx_dtype {
    return switch (d) {
        .U32 => .uint32,
        .BF16 => .bfloat16,
    };
}

pub const Segment = struct {
    /// Relative to the record start.
    offset: u64,
    length: u64,
    dtype: Dtype,
    shape: [3]u64 = @splat(0),
    rank: u8,
};

pub const Layer = struct {
    /// The model layer this routed layer is (`mlp_layer_types[layer] == "sparse"`).
    model_layer: u32,
    record_bytes: u64,
    logical_bytes: u64,
    base_offset: u64,
    segments: [n_components]Segment,
};

/// One projection's slot arrays as MLX's `gather_qmm` binds them: w u32 [rows, out, in * bits / 32], scales and
/// biases bf16 [rows, out, in / 64].
pub const Arrays = quant.GatherQmm.Arrays(mlx.mlx_array);
pub const BankArrays = quant.BankArrays(Arrays);

pub fn bankArraysOf(x: [n_components]mlx.mlx_array) BankArrays {
    return .{
        .gate = .{ .w = x[0], .scales = x[1], .biases = x[2] },
        .up = .{ .w = x[3], .scales = x[4], .biases = x[5] },
        .down = .{ .w = x[6], .scales = x[7], .biases = x[8] },
    };
}

/// A record's two read ranges.
pub const Spans = struct { gu_offset: u64, down_offset: u64 };

/// A bank's slot geometry as the bill and the module read it (`Bank.geometryOf`): one stream layer per routed layer,
/// one record per expert, one row per fill unit.
pub const Geometry = glm.Geometry;
pub const LayerSlots = glm.LayerSlots;

/// The segment table of one record at `bits`, hidden `hidden`, intermediate `inter` (the contract's order), and its
/// logical bytes; null for dims that do not pack at group 64.
pub fn layerSegments(bits: u32, hidden: u64, inter: u64) ?[n_components]Segment {
    if (bits * hidden % 32 != 0 or bits * inter % 32 != 0 or hidden % glm.group_size != 0 or inter % glm.group_size != 0) return null;
    var segs: [n_components]Segment = undefined;
    var off: u64 = 0;
    for (0..3) |p| {
        const out: u64 = if (p == 2) hidden else inter;
        const in: u64 = if (p == 2) inter else hidden;
        const parts = [3]Segment{
            .{ .offset = 0, .length = out * (in * bits / 32) * 4, .dtype = .U32, .shape = .{ out, in * bits / 32, 0 }, .rank = 2 },
            .{ .offset = 0, .length = out * (in / glm.group_size) * 2, .dtype = .BF16, .shape = .{ out, in / glm.group_size, 0 }, .rank = 2 },
            .{ .offset = 0, .length = out * (in / glm.group_size) * 2, .dtype = .BF16, .shape = .{ out, in / glm.group_size, 0 }, .rank = 2 },
        };
        for (parts, 0..) |sg, j| {
            segs[p * 3 + j] = sg;
            segs[p * 3 + j].offset = off;
            off += sg.length;
        }
    }
    return segs;
}

pub fn logicalBytes(segs: *const [n_components]Segment) u64 {
    return segs[n_components - 1].offset + segs[n_components - 1].length;
}

/// A record's bytes in the sidecar: its logical bytes rounded up to the alignment.
pub fn recordBytes(logical: u64) u64 {
    return std.mem.alignForward(u64, logical, record_alignment);
}

pub const Diag = @import("sdk").Diag;

pub const Refusal = error{
    BankDirNotAbsolute,
    ManifestMissing,
    ManifestSyntax,
    ManifestFormat,
    ModelType,
    QuantNotImplemented,
    DimsMismatch,
    LayerGeometry,
    SidecarGeometry,
    SidecarMissing,
    SidecarOpen,
    RecordCount,
    RecordGeometry,
    RecordDuplicate,
    RecordSha256,
    ParityNotPassed,
    SnapshotDir,
    SnapshotGeometry,
    SnapshotShardMissing,
    SnapshotShardSymlink,
    SnapshotShardOpen,
    SnapshotShardSize,
    SnapshotShardHeader,
    SnapshotTensor,
    SnapshotExtents,
};

const refuse = bank_file.refuse;

const SegJson = struct { component: []const u8, dtype: []const u8, shape: []const u64, offset: u64, length: u64 };
const LayerJson = struct { layer: u64, index: u64, record_bytes: u64, logical_bytes: u64, base_offset: u64, segments: []const SegJson };
const RecordJson = struct { layer: u64, index: ?u64 = null, expert: u64, sidecar_offset: u64, record_bytes: u64, logical_bytes: u64, sha256: ?[]const u8 = null };
const SnapTensorJson = struct { component: []const u8, name: []const u8, shard: []const u8, dtype: []const u8, shape: []const u64, data_offsets: [2]u64 };
const SnapLayerJson = struct { layer: u64, index: u64, tensors: []const SnapTensorJson };
const SnapShardJson = struct { file: []const u8, size: u64, data_start: u64 };
const SnapshotJson = struct { dir: []const u8, shards: []const SnapShardJson, layers: []const SnapLayerJson };
const ManifestJson = struct {
    format: []const u8,
    model_type: ?[]const u8 = null,
    quantization: struct { mode: []const u8, bits: u64, group_size: u64 },
    dims: struct { hidden: u64, inter: u64, n_experts: u64, n_layers: u64 },
    components: ?[]const []const u8 = null,
    layers: []const LayerJson,
    sidecar: struct { file: []const u8 = "", alignment: u64, size: u64 },
    snapshot: ?SnapshotJson = null,
    records: []const RecordJson,
    parity: struct { all_pass: bool },
};

/// A snapshot bank's source as its manifest gives it (`Bank.adopt` checked it against the record layout; `Bank.open`
/// checks it against the shards).
pub const Snapshot = struct {
    arena: std.heap.ArenaAllocator,
    /// Relative to the pack directory.
    dir: []const u8,
    shards: []const Shard,
    /// [layer * n_components + component]: the stacked tensor of that component.
    tensors: []const Tensor,

    pub const Shard = struct { file: []const u8, size: u64, data_start: u64 };
    /// `begin` and `end` from the shard's data start, as its header's `data_offsets`.
    pub const Tensor = struct { shard: u32, begin: u64, end: u64 };
};

/// A routed layer's stacked tensor of component `k` in an mlx-lm snapshot.
pub fn snapshotTensorName(buf: []u8, model_layer: u32, k: usize) []const u8 {
    const projs = [_][]const u8{ "gate", "up", "down" };
    const parts = [_][]const u8{ "weight", "scales", "biases" };
    return std.fmt.bufPrint(buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.{s}", .{ model_layer, projs[k / 3], parts[k % 3] }) catch unreachable;
}

/// `snapshot.dir`'s rule: a relative path of at most `snapshot_max_up` `..` and then one or more names (no `.`, no
/// empty part, no `..` after a name).
pub fn snapshotDirOk(dir: []const u8) bool {
    var it = std.mem.splitScalar(u8, dir, '/');
    var up: u32 = 0;
    var names: u32 = 0;
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".")) return false;
        if (std.mem.eql(u8, part, "..")) {
            if (names > 0) return false;
            up += 1;
        } else names += 1;
    }
    return up <= snapshot_max_up and names > 0;
}

pub const Bank = struct {
    allocator: std.mem.Allocator,
    bits: u32 = 0,
    hidden: u64 = 0,
    inter: u64 = 0,
    n_experts: u32 = 0,
    /// The routed layers in model order: the bank's layer index is the stream's layer.
    layers: []Layer = &.{},
    /// Each layer's slots (`geometryOf`): its logical bytes a row, its experts, one row a unit.
    slots: []LayerSlots = &.{},
    /// sha256 of each record's logical bytes, [layer * n_experts + expert]; stored, not verified at open
    /// (`scripts/glm53_pack.py --verify` does).
    digests: [][32]u8 = &.{},
    /// experts.bin's path; a snapshot bank's snapshot directory.
    sidecar_path: [:0]const u8 = "",
    /// experts.bin, opened once for the reader (`openUncached`: read-only, O_NOFOLLOW, F_NOCACHE, no read-ahead); a
    /// snapshot bank's extent file over `shards`.
    sidecar: expert_io.UncachedFd = .{ .fd = -1, .size = 0 },
    /// A snapshot bank: its manifest's source, its shards opened as experts.bin is, and the extent file over them.
    snapshot: ?Snapshot = null,
    shards: []expert_io.UncachedFd = &.{},
    extents: ?expert_io.ExtentFile = null,

    /// Parses `dir`'s manifest, checks it against the model's config (rules 1-6 of the pack's contract) and opens
    /// experts.bin, once.
    pub fn open(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const glm.Config, diag: ?*Diag) !Bank {
        return bank_file.open(Bank, ManifestJson, manifest_file, allocator, io, dir, c, diag, true);
    }

    /// The bank's geometry from its manifest alone (every rule but the sidecar's file), for the bill: no reader,
    /// no descriptor. Its layers in `allocator`.
    pub fn geometry(allocator: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const glm.Config, diag: ?*Diag) !Geometry {
        var b = try bank_file.open(Bank, ManifestJson, manifest_file, allocator, io, dir, c, diag, false);
        defer b.deinit();
        var g = b.geometryOf();
        g.layers = try allocator.dupe(LayerSlots, g.layers);
        return g;
    }

    /// What the bill and the stream's options read of a bank: each routed layer's slots, and its widest record's bytes
    /// and read span (`Stream.stagingBytes`). The layers borrow the bank's.
    pub fn geometryOf(self: *const Bank) Geometry {
        var g: Geometry = .{ .layers = self.slots, .widest_record = 0, .widest_span = 0 };
        for (self.layers) |l| {
            g.widest_record = @max(g.widest_record, l.logical_bytes);
            const gu = l.segments[gu_components].offset;
            g.widest_span = @max(g.widest_span, @max(gu, l.logical_bytes - gu));
        }
        // One record per expert: a routed id's span is its record; one scratch, at the widest layer's arrays.
        g.spec_record = g.widest_record;
        // A snapshot bank's reader: an extent per segment of every record, the longest one a bounce buffer's run.
        if (self.snapshot != null) for (self.layers) |l| {
            g.extents += @as(u64, self.n_experts) * n_components;
            for (l.segments) |sg| g.extent_widest = @max(g.extent_widest, sg.length);
        };
        for (self.slots) |sl| {
            if (sl.record_bytes == g.widest_record) {
                g.scratch[0] = sl.array_bytes;
                break;
            }
        }
        return g;
    }

    pub fn deinit(self: *Bank) void {
        if (self.extents) |x| x.close() else if (self.sidecar.fd >= 0) self.sidecar.close();
        for (self.shards) |f| if (f.fd >= 0) f.close();
        self.allocator.free(self.shards);
        if (self.snapshot) |*sn| sn.arena.deinit();
        self.allocator.free(self.layers);
        self.allocator.free(self.slots);
        self.allocator.free(self.digests);
        if (self.sidecar_path.len > 0) self.allocator.free(self.sidecar_path);
        self.* = undefined;
    }

    pub fn recordOffset(self: *const Bank, layer: u32, expert: u32) u64 {
        const l = &self.layers[layer];
        return l.base_offset + @as(u64, expert) * l.record_bytes;
    }

    pub fn spans(self: *const Bank, layer: u32, expert: u32) Spans {
        const off = self.recordOffset(layer, expert);
        return .{ .gu_offset = off, .down_offset = off + self.layers[layer].segments[gu_components].offset };
    }

    pub fn digest(self: *const Bank, layer: u32, expert: u32) *const [32]u8 {
        return &self.digests[@as(usize, layer) * self.n_experts + expert];
    }

    /// The bank's description for the gather quant's claim (`sdk_ext.quant.BankPeek`): its `quantization` object
    /// and dims, in `a`.
    pub fn peek(self: *const Bank, a: std.mem.Allocator) !quant.BankPeek {
        const q = try std.fmt.allocPrint(a, "{{\"mode\":\"affine\",\"bits\":{d},\"group_size\":{d}}}", .{ self.bits, glm.group_size });
        return bank_file.peek(a, q, self.hidden, self.inter, self.n_experts, self.layers.len);
    }

    /// The pack's rules against the model's config (`bank_file.open`); returns the records' bytes.
    pub fn adopt(self: *Bank, _: std.mem.Allocator, m: *const ManifestJson, c: *const glm.Config, diag: ?*Diag) (Refusal || std.mem.Allocator.Error)!u64 {
        const a = self.allocator;
        // 1. The format: experts.bin's, or the snapshot bank's with its `snapshot` object.
        const snap = std.mem.eql(u8, m.format, snapshot_format);
        if (!snap and !std.mem.eql(u8, m.format, format)) return refuse(diag, error.ManifestFormat, manifest_file ++ ": format \"{s}\" is not " ++ format ++ " or " ++ snapshot_format, .{m.format});
        if (snap != (m.snapshot != null)) return refuse(diag, error.ManifestFormat, manifest_file ++ ": format \"{s}\" {s} a snapshot object", .{ m.format, if (snap) "without" else "with" });
        if (m.model_type) |t| if (!std.mem.eql(u8, t, glm.model_type)) return refuse(diag, error.ModelType, manifest_file ++ ": model_type \"{s}\" is not " ++ glm.model_type, .{t});
        // 2. The quantization and the dims against config.json.
        const q = m.quantization;
        if (!std.mem.eql(u8, q.mode, "affine") or (q.bits != 3 and q.bits != 4) or q.group_size != glm.group_size)
            return refuse(diag, error.QuantNotImplemented, manifest_file ++ ": quantization {s} at {d} bits, group {d} (this build reads affine at 3 or 4 bits, group 64)", .{ q.mode, q.bits, q.group_size });
        const d = m.dims;
        const n_layers = c.nSparse();
        if (d.hidden != c.hidden_size or d.inter != c.moe_intermediate_size or d.n_experts != c.n_routed_experts or d.n_layers != n_layers)
            return refuse(diag, error.DimsMismatch, manifest_file ++ ": dims hidden {d} / inter {d} / {d} experts / {d} layers, config.json {d} / {d} / {d} / {d}", .{ d.hidden, d.inter, d.n_experts, d.n_layers, c.hidden_size, c.moe_intermediate_size, c.n_routed_experts, n_layers });
        if (m.components) |cs| {
            if (cs.len != n_components) return refuse(diag, error.LayerGeometry, manifest_file ++ ": {d} components, the record has {d}", .{ cs.len, n_components });
            for (cs, 0..) |s, i| if (!std.mem.eql(u8, s, Component.names[i])) return refuse(diag, error.LayerGeometry, manifest_file ++ ": component {d} is \"{s}\", want \"{s}\"", .{ i, s, Component.names[i] });
        }
        var sparse0: [glm.max_layers]u32 = undefined;
        var pb: [96]u8 = undefined;
        const expert_path = std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp.gate_proj", .{c.sparseLayers(&sparse0)[0]}) catch unreachable;
        if (q.bits != c.quant.bitsOf(expert_path)) return refuse(diag, error.QuantNotImplemented, manifest_file ++ ": {d}-bit records, config.json quantizes the experts at {d} bits", .{ q.bits, c.quant.bitsOf(expert_path) });
        self.bits = @intCast(q.bits);
        self.hidden = d.hidden;
        self.inter = d.inter;
        self.n_experts = @intCast(d.n_experts);
        // 3. The layers: the sparse layers in order, each segment as the contract derives it, offsets contiguous.
        const want = layerSegments(self.bits, d.hidden, d.inter) orelse return refuse(diag, error.DimsMismatch, manifest_file ++ ": hidden {d} / inter {d} do not pack at {d} bits, group 64", .{ d.hidden, d.inter, self.bits });
        const logical = logicalBytes(&want);
        const record = recordBytes(logical);
        if (m.layers.len != n_layers) return refuse(diag, error.LayerGeometry, manifest_file ++ ": {d} layer entries, config.json has {d} sparse layers", .{ m.layers.len, n_layers });
        var sparse: [glm.max_layers]u32 = undefined;
        const model_layers = c.sparseLayers(&sparse);
        self.layers = try a.alloc(Layer, n_layers);
        for (m.layers, self.layers, model_layers, 0..) |lj, *l, ml, i| {
            if (lj.layer != ml or lj.index != i) return refuse(diag, error.LayerGeometry, manifest_file ++ ": layer entry {d} is layer {d} index {d}, want sparse layer {d} at index {d}", .{ i, lj.layer, lj.index, ml, i });
            if (lj.segments.len != n_components) return refuse(diag, error.LayerGeometry, manifest_file ++ ": layer {d} has {d} segments", .{ ml, lj.segments.len });
            for (lj.segments, want, 0..) |sj, w, k| {
                const dt = std.meta.stringToEnum(Dtype, sj.dtype);
                if (!std.mem.eql(u8, sj.component, Component.names[k]) or dt == null or dt.? != w.dtype or sj.offset != w.offset or sj.length != w.length or
                    !std.mem.eql(u64, sj.shape, w.shape[0..w.rank]))
                    return refuse(diag, error.LayerGeometry, manifest_file ++ ": layer {d} segment {d} ({s} {s} {any} at {d}, {d} B) differs from the contract's {s} {t} {any} at {d}, {d} B", .{ ml, k, sj.component, sj.dtype, sj.shape, sj.offset, sj.length, Component.names[k], w.dtype, w.shape[0..w.rank], w.offset, w.length });
            }
            const base = @as(u64, i) * d.n_experts * record;
            if (lj.logical_bytes != logical or lj.record_bytes != record or lj.base_offset != base)
                return refuse(diag, error.LayerGeometry, manifest_file ++ ": layer {d} logical / record / base {d} / {d} / {d}, want {d} / {d} / {d}", .{ ml, lj.logical_bytes, lj.record_bytes, lj.base_offset, logical, record, base });
            l.* = .{ .model_layer = ml, .record_bytes = record, .logical_bytes = logical, .base_offset = base, .segments = want };
        }
        self.slots = try a.alloc(LayerSlots, n_layers);
        for (self.slots, self.layers) |*sl, l| {
            sl.* = .{ .record_bytes = l.logical_bytes, .n_records = self.n_experts };
            for (&sl.array_bytes, l.segments) |*x, sg| x.* = sg.length;
        }
        // 4. The sidecar.
        const sc = m.sidecar;
        const total = @as(u64, n_layers) * d.n_experts * record;
        if (snap) {
            if (sc.file.len != 0) return refuse(diag, error.SidecarGeometry, manifest_file ++ ": a snapshot bank names sidecar file \"{s}\"", .{sc.file});
        } else if (!bank_file.plainName(sc.file)) return refuse(diag, error.SidecarGeometry, manifest_file ++ ": sidecar file \"{s}\" is not a plain file name", .{sc.file});
        if (sc.alignment != record_alignment) return refuse(diag, error.SidecarGeometry, manifest_file ++ ": sidecar alignment {d}, want {d}", .{ sc.alignment, record_alignment });
        if (sc.size != total) return refuse(diag, error.SidecarGeometry, manifest_file ++ ": sidecar size {d}, want {d} layers x {d} experts x {d} B = {d}", .{ sc.size, n_layers, d.n_experts, record, total });
        // 5. The records: every (layer, expert) once, at its offset.
        const n_rec = @as(usize, n_layers) * self.n_experts;
        if (m.records.len != n_rec) return refuse(diag, error.RecordCount, manifest_file ++ ": {d} records, want {d} x {d}", .{ m.records.len, n_layers, self.n_experts });
        self.digests = try a.alloc([32]u8, n_rec);
        const seen = try a.alloc(bool, n_rec);
        defer a.free(seen);
        @memset(seen, false);
        for (m.records) |r| {
            const li = for (model_layers, 0..) |ml, i| {
                if (ml == r.layer) break i;
            } else return refuse(diag, error.RecordGeometry, manifest_file ++ ": record of layer {d}, not a sparse layer", .{r.layer});
            if (r.index) |ix| if (ix != li) return refuse(diag, error.RecordGeometry, manifest_file ++ ": record of layer {d} names index {d}, want {d}", .{ r.layer, ix, li });
            if (r.expert >= self.n_experts) return refuse(diag, error.RecordGeometry, manifest_file ++ ": record ({d}, {d}) out of range", .{ r.layer, r.expert });
            const k = li * self.n_experts + r.expert;
            if (seen[k]) return refuse(diag, error.RecordDuplicate, manifest_file ++ ": record ({d}, {d}) duplicated", .{ r.layer, r.expert });
            seen[k] = true;
            const l = &self.layers[li];
            if (r.sidecar_offset != l.base_offset + r.expert * record or r.record_bytes != record or r.logical_bytes != logical)
                return refuse(diag, error.RecordGeometry, manifest_file ++ ": record ({d}, {d}) at {d} ({d} / {d} B), want {d} ({d} / {d} B)", .{ r.layer, r.expert, r.sidecar_offset, r.record_bytes, r.logical_bytes, l.base_offset + r.expert * record, record, logical });
            // A snapshot bank's record the converter did not read has no digest (zeros here).
            const sha = r.sha256 orelse {
                if (!snap) return refuse(diag, error.RecordSha256, manifest_file ++ ": record ({d}, {d}) has no sha256", .{ r.layer, r.expert });
                self.digests[k] = @splat(0);
                continue;
            };
            if (sha.len != 64) return refuse(diag, error.RecordSha256, manifest_file ++ ": record ({d}, {d}) sha256 is not 64 hex digits", .{ r.layer, r.expert });
            _ = std.fmt.hexToBytes(&self.digests[k], sha) catch return refuse(diag, error.RecordSha256, manifest_file ++ ": record ({d}, {d}) sha256 is not hex", .{ r.layer, r.expert });
        }
        // 6. The converter's parity.
        if (!m.parity.all_pass) return refuse(diag, error.ParityNotPassed, manifest_file ++ ": parity.all_pass is not true", .{});
        // 7. A snapshot bank's source.
        if (m.snapshot) |*sj| try self.adoptSnapshot(sj, diag);
        return total;
    }

    /// Rule 7: the snapshot's directory by `snapshotDirOk`, its shards plain file names, and for every routed layer the
    /// nine stacked tensors by name, each the segment's dtype at `[n_experts] ++ shape` inside its shard.
    fn adoptSnapshot(self: *Bank, sj: *const SnapshotJson, diag: ?*Diag) (Refusal || std.mem.Allocator.Error)!void {
        self.snapshot = .{ .arena = std.heap.ArenaAllocator.init(self.allocator), .dir = "", .shards = &.{}, .tensors = &.{} };
        const sn = &self.snapshot.?;
        const a = sn.arena.allocator();
        if (!snapshotDirOk(sj.dir)) return refuse(diag, error.SnapshotDir, manifest_file ++ ": snapshot.dir \"{s}\" is not a relative path of at most {d} \"..\" and then names", .{ sj.dir, snapshot_max_up });
        sn.dir = try a.dupe(u8, sj.dir);
        if (sj.shards.len == 0) return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot.shards is empty", .{});
        const shards = try a.alloc(Snapshot.Shard, sj.shards.len);
        for (sj.shards, shards, 0..) |x, *sh, i| {
            if (!bank_file.plainName(x.file)) return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot shard \"{s}\" is not a plain file name", .{x.file});
            for (sj.shards[0..i]) |y| if (std.mem.eql(u8, x.file, y.file)) return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot shard \"{s}\" is listed twice", .{x.file});
            if (x.data_start < 10 or x.data_start > x.size) return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot shard \"{s}\" has data from {d} in {d} B", .{ x.file, x.data_start, x.size });
            sh.* = .{ .file = try a.dupe(u8, x.file), .size = x.size, .data_start = x.data_start };
        }
        sn.shards = shards;
        if (sj.layers.len != self.layers.len) return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot has {d} layers, the bank {d}", .{ sj.layers.len, self.layers.len });
        const tensors = try a.alloc(Snapshot.Tensor, self.layers.len * n_components);
        for (sj.layers, self.layers, 0..) |lj, l, i| {
            if (lj.layer != l.model_layer or lj.index != i or lj.tensors.len != n_components)
                return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot layer entry {d} is layer {d} index {d} with {d} tensors, want layer {d} index {d} with {d}", .{ i, lj.layer, lj.index, lj.tensors.len, l.model_layer, i, n_components });
            for (lj.tensors, l.segments, 0..) |t, sg, k| {
                var nb: [96]u8 = undefined;
                const name = snapshotTensorName(&nb, l.model_layer, k);
                if (!std.mem.eql(u8, t.component, Component.names[k]) or !std.mem.eql(u8, t.name, name))
                    return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": snapshot layer {d} tensor {d} is {s} \"{s}\", want {s} \"{s}\"", .{ l.model_layer, k, t.component, t.name, Component.names[k], name });
                const dt = std.meta.stringToEnum(Dtype, t.dtype);
                const bytes = @as(u64, self.n_experts) * sg.length;
                if (dt == null or dt.? != sg.dtype or t.shape.len != 1 + @as(usize, sg.rank) or t.shape[0] != self.n_experts or !std.mem.eql(u64, t.shape[1..], sg.shape[0..sg.rank]) or
                    t.data_offsets[1] < t.data_offsets[0] or t.data_offsets[1] - t.data_offsets[0] != bytes)
                    return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": {s} is {s} {any} at [{d}, {d}), want {t} [{d}] ++ {any} in {d} B", .{ name, t.dtype, t.shape, t.data_offsets[0], t.data_offsets[1], sg.dtype, self.n_experts, sg.shape[0..sg.rank], bytes });
                const si = for (shards, 0..) |sh, x| {
                    if (std.mem.eql(u8, sh.file, t.shard)) break x;
                } else return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": {s} is in \"{s}\", not one of snapshot.shards", .{ name, t.shard });
                if (t.data_offsets[1] > shards[si].size - shards[si].data_start)
                    return refuse(diag, error.SnapshotGeometry, manifest_file ++ ": {s} ends at {d}, past {s}'s {d} B", .{ name, shards[si].data_start + t.data_offsets[1], shards[si].file, shards[si].size });
                tensors[i * n_components + k] = .{ .shard = @intCast(si), .begin = t.data_offsets[0], .end = t.data_offsets[1] };
            }
        }
        sn.tensors = tensors;
    }

    /// A snapshot bank's reads (`bank_file.open`; false: the bank reads experts.bin): each shard opened as experts.bin
    /// is (a symlink refused) at the manifest's size, every tensor's dtype, shape and data offsets as the shard's own
    /// header gives them, then the extent file (segment k of record (layer, e): the tensor's bytes from `e * length`).
    pub fn openSource(self: *Bank, a: std.mem.Allocator, dir: []const u8, size: u64, diag: ?*Diag) !bool {
        const sn = if (self.snapshot) |*x| x else return false;
        self.sidecar_path = try std.fmt.allocPrintSentinel(self.allocator, "{s}/{s}", .{ dir, sn.dir }, 0);
        const fds = try self.allocator.alloc(expert_io.UncachedFd, sn.shards.len);
        @memset(fds, .{ .fd = -1, .size = 0 });
        self.shards = fds;
        const starts = try a.alloc(u64, self.layers.len * n_components);
        for (sn.shards, fds, 0..) |sh, *fd, si| {
            const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ self.sidecar_path, sh.file }, 0);
            var errno: c_int = 0;
            fd.* = expert_io.openUncached(path.ptr, &errno) catch |e| return switch (e) {
                error.NotFound => refuse(diag, error.SnapshotShardMissing, "{s}: not found", .{path}),
                error.OpenFailed => if (errno == @intFromEnum(std.posix.E.LOOP))
                    refuse(diag, error.SnapshotShardSymlink, "{s} is a symlink (a snapshot bank reads the shard files themselves)", .{path})
                else
                    refuse(diag, error.SnapshotShardOpen, "{s}: open(O_RDONLY | O_NOFOLLOW) failed, errno {d}", .{ path, errno }),
                error.StatFailed => refuse(diag, error.SnapshotShardOpen, "{s}: fstat failed", .{path}),
                error.NotRegularFile => refuse(diag, error.SnapshotShardOpen, "{s} is not a regular file", .{path}),
                error.NoCacheRefused => refuse(diag, error.SnapshotShardOpen, "{s}: F_NOCACHE / F_RDAHEAD refused", .{path}),
            };
            if (fd.size != sh.size) return refuse(diag, error.SnapshotShardSize, "{s} is {d} B, the manifest's shard {d} B", .{ path, fd.size, sh.size });
            var ck = try checkpoint.Checkpoint.openFile(a, path, diag);
            defer ck.deinit();
            const data_start = ck.shards.items[0].data_start;
            if (data_start != sh.data_start) return refuse(diag, error.SnapshotShardHeader, "{s}: its data starts at {d}, the manifest's at {d}", .{ path, data_start, sh.data_start });
            for (self.layers, 0..) |l, li| for (l.segments, 0..) |sg, k| {
                const t = sn.tensors[li * n_components + k];
                if (t.shard != si) continue;
                var nb: [96]u8 = undefined;
                const name = snapshotTensorName(&nb, l.model_layer, k);
                const h = ck.tensors.get(name) orelse return refuse(diag, error.SnapshotTensor, "{s}: not in the header of {s}", .{ name, path });
                const want: checkpoint.StDtype = switch (sg.dtype) {
                    .U32 => .U32,
                    .BF16 => .BF16,
                };
                if (h.dtype != want or h.rank != 1 + sg.rank or h.shape[0] != self.n_experts or !std.mem.eql(u64, h.shape[1..h.rank], sg.shape[0..sg.rank]))
                    return refuse(diag, error.SnapshotTensor, "{s}: {t} {any} in the header of {s}, want {t} [{d}] ++ {any}", .{ name, h.dtype, h.shape[0..h.rank], path, want, self.n_experts, sg.shape[0..sg.rank] });
                if (h.begin != data_start + t.begin or h.end != data_start + t.end)
                    return refuse(diag, error.SnapshotTensor, "{s}: data offsets [{d}, {d}) in the header of {s}, the manifest's [{d}, {d})", .{ name, h.begin - data_start, h.end - data_start, path, t.begin, t.end });
                starts[li * n_components + k] = h.begin;
            };
        }
        const extents = try a.alloc(expert_io.Extent, self.layers.len * self.n_experts * n_components);
        var n: usize = 0;
        for (self.layers, 0..) |l, li| for (0..self.n_experts) |e| for (l.segments, 0..) |sg, k| {
            const at = li * n_components + k;
            extents[n] = .{ .virt = l.base_offset + e * l.record_bytes + sg.offset, .real = starts[at] + e * sg.length, .len = sg.length, .file = sn.tensors[at].shard };
            n += 1;
        };
        self.extents = expert_io.ExtentFile.open(a, fds, extents, size) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return refuse(diag, error.SnapshotExtents, "{s}: the extent file over the snapshot's shards: {s}", .{ self.sidecar_path, @errorName(e) }),
        };
        self.sidecar = self.extents.?.fd;
        return true;
    }
};

// ── synthetic packs (tests) ──

const testing = std.testing;

/// Deterministic, position-dependent bytes (`expert_bank.fillPattern`).
pub const fillPattern = @import("rt/streamed/expert/bank.zig").fillPattern;

/// A synthetic bank: `experts.bin` (every record its own pattern) and its manifest, for a config's sparse layers; each
/// field below perturbs one rule. The geometry is written out here independently of `layerSegments`.
pub const Synth = struct {
    bits: u32 = 4,
    format: []const u8 = format,
    mode: []const u8 = "affine",
    group_size: u64 = 64,
    hidden_delta: u64 = 0,
    layer_index_delta: u64 = 0,
    seg_len_delta: u64 = 0,
    base_delta: u64 = 0,
    sidecar_size_delta: u64 = 0,
    sidecar_alignment: u64 = 4096,
    sidecar_file: []const u8 = "experts.bin",
    drop_record: bool = false,
    dup_record: bool = false,
    record_offset_delta: u64 = 0,
    bad_sha: bool = false,
    all_pass: bool = true,
    truncate_file: bool = false,
    no_manifest: bool = false,
    /// The scale and bias segments small and centring the codes, so a module over the bank computes finite values.
    finite: bool = false,
    /// A snapshot bank's manifest: its `snapshot` object (`writeSnapshot`'s text); no experts.bin is written. With it
    /// `format` is the snapshot format's and `sidecar_file` empty (the manifest then names none).
    snapshot: ?[]const u8 = null,
};

/// Writes `s`'s bank for `c` into `dir`; returns the experts.bin image (caller frees).
pub fn writeSynth(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, s: Synth) ![]u8 {
    const Sha256 = std.crypto.hash.sha2.Sha256;
    const h: u64 = c.hidden_size;
    const i_: u64 = c.moe_intermediate_size;
    const names = Component.names;
    var lens: [n_components]u64 = undefined;
    var shapes: [n_components][2]u64 = undefined;
    for (0..3) |p| {
        const out: u64 = if (p == 2) h else i_;
        const in: u64 = if (p == 2) i_ else h;
        shapes[p * 3] = .{ out, in * s.bits / 32 };
        lens[p * 3] = out * in * s.bits / 8;
        shapes[p * 3 + 1] = .{ out, in / 64 };
        lens[p * 3 + 1] = out * (in / 64) * 2;
        shapes[p * 3 + 2] = shapes[p * 3 + 1];
        lens[p * 3 + 2] = lens[p * 3 + 1];
    }
    var logical: u64 = 0;
    for (lens) |n| logical += n;
    const rb = (logical + 4095) / 4096 * 4096;
    var sparse: [glm.max_layers]u32 = undefined;
    const layers = c.sparseLayers(&sparse);
    const ne: u64 = c.n_routed_experts;
    const total = layers.len * ne * rb;
    const bin = try a.alloc(u8, total);
    errdefer a.free(bin);
    @memset(bin, 0);
    const shas = try a.alloc([64]u8, layers.len * ne);
    defer a.free(shas);
    for (0..layers.len) |l| for (0..ne) |e| {
        const off = (l * ne + e) * rb;
        fillPattern(bin[off .. off + logical], 1 + l * 1000 + e);
        if (s.finite) {
            var prng = std.Random.DefaultPrng.init(off);
            const levels: f32 = @floatFromInt((@as(u32, 1) << @intCast(s.bits)) - 1);
            var at: u64 = off;
            for (lens, 0..) |len, k| {
                if (k % 3 != 0) for (0..len / 2) |i| {
                    const v: f32 = (0.08 / levels) * (0.75 + 0.5 * prng.random().float(f32)) * @as(f32, if (k % 3 == 1) 1 else -0.5 * levels);
                    std.mem.writeInt(u16, bin[at + 2 * i ..][0..2], @truncate(@as(u32, @bitCast(v)) >> 16), .little);
                };
                at += len;
            }
        }
        var dg: [32]u8 = undefined;
        Sha256.hash(bin[off .. off + logical], &dg, .{});
        shas[l * ne + e] = std.fmt.bytesToHex(dg, .lower);
    };
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.print(a, "{{\"format\":\"{s}\",\"model_type\":\"glm_moe_dsa\",\"source\":{{\"repo\":\"synthetic\",\"revision\":null}},\"quantization\":{{\"mode\":\"{s}\",\"bits\":{d},\"group_size\":{d}}},", .{ s.format, s.mode, s.bits, s.group_size });
    try j.print(a, "\"dims\":{{\"hidden\":{d},\"inter\":{d},\"n_experts\":{d},\"n_layers\":{d}}},\"components\":[", .{ h + s.hidden_delta, i_, ne, layers.len });
    for (names, 0..) |n, k| try j.print(a, "{s}\"{s}\"", .{ if (k == 0) "" else ",", n });
    try j.appendSlice(a, "],\"layers\":[");
    for (layers, 0..) |ml, l| {
        const index = l + (if (l == 1) s.layer_index_delta else 0);
        try j.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"record_bytes\":{d},\"logical_bytes\":{d},\"base_offset\":{d},\"segments\":[", .{ if (l == 0) "" else ",", ml, index, rb, logical, l * ne * rb + (if (l == 1) s.base_delta else 0) });
        var off: u64 = 0;
        for (0..n_components) |k| {
            const len = lens[k] + (if (l == 1 and k == 4) s.seg_len_delta else 0);
            try j.print(a, "{s}{{\"component\":\"{s}\",\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"offset\":{d},\"length\":{d}}}", .{ if (k == 0) "" else ",", names[k], if (k % 3 == 0) "U32" else "BF16", shapes[k][0], shapes[k][1], off, len });
            off += lens[k];
        }
        try j.appendSlice(a, "]}");
    }
    try j.appendSlice(a, "],\"sidecar\":{");
    if (s.sidecar_file.len > 0) try j.print(a, "\"file\":\"{s}\",", .{s.sidecar_file});
    try j.print(a, "\"alignment\":{d},\"size\":{d}}},", .{ s.sidecar_alignment, total + s.sidecar_size_delta });
    if (s.snapshot) |text| try j.print(a, "\"snapshot\":{s},", .{text});
    try j.appendSlice(a, "\"records\":[");
    var first = true;
    for (layers, 0..) |ml, l| for (0..ne) |e| {
        if (s.drop_record and l == 1 and e == 3) continue;
        const ee = if (s.dup_record and l == 1 and e == 3) 2 else e;
        var off = (l * ne + ee) * rb;
        if (l == 1 and e == 2) off += s.record_offset_delta;
        const sha: []const u8 = if (s.bad_sha and l == 0 and e == 1) "abc" else &shas[l * ne + ee];
        try j.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"expert\":{d},\"sidecar_offset\":{d},\"record_bytes\":{d},\"logical_bytes\":{d},\"sha256\":\"{s}\"}}", .{ if (first) "" else ",", ml, l, ee, off, rb, logical, sha });
        first = false;
    };
    try j.print(a, "],\"parity\":{{\"all_pass\":{},\"checked\":{d},\"total\":{d},\"method\":\"bytes-equal-source\"}}}}", .{ s.all_pass, layers.len * ne, layers.len * ne });
    if (!s.no_manifest) try dir.writeFile(io, .{ .sub_path = manifest_file, .data = j.items });
    if (s.snapshot == null) try dir.writeFile(io, .{ .sub_path = "experts.bin", .data = if (s.truncate_file) bin[0 .. total - 4096] else bin });
    return bin;
}

/// A synthetic snapshot (`writeSnapshot`): each field perturbs one thing a snapshot bank's open refuses.
pub const SnapSynth = struct {
    /// The manifest's `snapshot.dir` (the tests' pack and snapshot directories are siblings, `pack` and `snap`).
    dir: []const u8 = "../snap",
    /// The manifest's name for the first shard.
    shard_name: ?[]const u8 = null,
    /// The second shard's file ends 100 bytes early; with `sized_as_cut` the manifest gives that size.
    cut_shard: bool = false,
    sized_as_cut: bool = false,
    missing_shard: bool = false,
    /// The first shard's name is a link to its file.
    symlink_shard: bool = false,
    /// The manifest places layer index 1's up.weight this many bytes on, or in the next shard.
    shift_offset: u64 = 0,
    wrong_shard: bool = false,
    /// The manifest starts the first shard's data this many bytes early.
    data_start_less: u64 = 0,
    /// The shard's own header: layer index 1's gate.scales as F16, its down.weight with the last two dims swapped,
    /// its up.biases under another name.
    header_dtype: bool = false,
    header_shape: bool = false,
    header_lacks: bool = false,
    /// The manifest's own entry of layer index 1's gate.weight: another name, another shape.
    manifest_name: bool = false,
    manifest_shape: bool = false,
};

pub const snapshot_shards = 3;

fn snapshotShardName(buf: []u8, i: usize) []const u8 {
    return std.fmt.bufPrint(buf, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ i + 1, snapshot_shards }) catch unreachable;
}

/// `image`'s records (`writeSynth`'s experts.bin, 4-bit) as an mlx-lm snapshot's shards in `dir`: per routed layer the
/// nine stacked tensors `[n_experts, out, in]`, a layer's spread over all three shards, each shard opening with a
/// tensor of odd length so no expert tensor starts on a block. Returns the manifest's `snapshot` object (caller frees).
pub fn writeSnapshot(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, image: []const u8, s: SnapSynth) ![]u8 {
    const st = @import("sdk").testing;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const ar = arena.allocator();
    const segs = layerSegments(4, c.hidden_size, c.moe_intermediate_size).?;
    const rb = recordBytes(logicalBytes(&segs));
    var sparse: [glm.max_layers]u32 = undefined;
    const layers = c.sparseLayers(&sparse);
    const ne: u64 = c.n_routed_experts;
    const Placed = struct { shard: usize, begin: u64, end: u64 };
    const placed = try ar.alloc(Placed, layers.len * n_components);
    var lists: [snapshot_shards]std.ArrayList(st.StTensor) = @splat(.empty);
    var ends: [snapshot_shards]u64 = undefined;
    for (&lists, &ends, 0..) |*list, *end, i| {
        end.* = 1001 + 2 * i;
        try list.append(ar, .{ .name = try std.fmt.allocPrint(ar, "model.layers.{d}.pad", .{i}), .dtype = "U8", .shape = try ar.dupe(u64, &.{end.*}), .len = end.* });
    }
    var l = layers.len;
    while (l > 0) {
        l -= 1;
        var k: usize = n_components;
        while (k > 0) {
            k -= 1;
            const sg = segs[k];
            const bytes = try ar.alloc(u8, ne * sg.length);
            for (0..ne) |e| @memcpy(bytes[e * sg.length ..][0..sg.length], image[(l * ne + e) * rb + sg.offset ..][0..sg.length]);
            const at = l * n_components + k;
            const si = (l + k + k / 3) % snapshot_shards;
            placed[at] = .{ .shard = si, .begin = ends[si], .end = ends[si] + bytes.len };
            ends[si] += bytes.len;
            var nb: [96]u8 = undefined;
            var name: []const u8 = try ar.dupe(u8, snapshotTensorName(&nb, layers[l], k));
            var dtype: []const u8 = @tagName(sg.dtype);
            var shape = [3]u64{ ne, sg.shape[0], sg.shape[1] };
            if (l == 1 and k == 1 and s.header_dtype) dtype = "F16";
            if (l == 1 and k == 6 and s.header_shape) shape = .{ ne, sg.shape[1], sg.shape[0] };
            if (l == 1 and k == 5 and s.header_lacks) name = try std.fmt.allocPrint(ar, "{s}_", .{name});
            try lists[si].append(ar, .{ .name = name, .dtype = dtype, .shape = try ar.dupe(u64, &shape), .len = bytes.len, .bytes = bytes });
        }
    }
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.print(a, "{{\"dir\":\"{s}\",\"shards\":[", .{s.dir});
    var starts: [snapshot_shards]u64 = undefined;
    for (lists, &starts, 0..) |list, *start, i| {
        var file: []const u8 = try st.safetensors(ar, list.items, .{ .metadata = true, .pad = true });
        start.* = 8 + std.mem.readInt(u64, file[0..8], .little);
        const full = file.len;
        if (i == 1 and s.cut_shard) file = file[0 .. file.len - 100];
        var nb: [64]u8 = undefined;
        const name = snapshotShardName(&nb, i);
        if (i == 0 and s.symlink_shard) {
            try dir.writeFile(io, .{ .sub_path = "shard.bin", .data = file });
            try dir.symLink(io, "shard.bin", name, .{});
        } else if (!(i == 2 and s.missing_shard)) try dir.writeFile(io, .{ .sub_path = name, .data = file });
        try j.print(a, "{s}{{\"file\":\"{s}\",\"size\":{d},\"data_start\":{d}}}", .{ if (i == 0) "" else ",", if (i == 0) s.shard_name orelse name else name, if (s.sized_as_cut) file.len else full, start.* - (if (i == 0) s.data_start_less else 0) });
    }
    try j.appendSlice(a, "],\"layers\":[");
    for (layers, 0..) |ml, li| {
        try j.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"tensors\":[", .{ if (li == 0) "" else ",", ml, li });
        for (segs, 0..) |sg, k| {
            const p = placed[li * n_components + k];
            const hit = li == 1 and k == 3;
            const first = li == 1 and k == 0;
            var nb: [96]u8 = undefined;
            var sb: [64]u8 = undefined;
            const shift = if (hit) s.shift_offset else 0;
            const shard = snapshotShardName(&sb, if (hit and s.wrong_shard) (p.shard + 1) % snapshot_shards else p.shard);
            try j.print(a, "{s}{{\"component\":\"{s}\",\"name\":\"{s}{s}\",\"shard\":\"{s}\",\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]}}", .{ if (k == 0) "" else ",", Component.names[k], snapshotTensorName(&nb, ml, k), if (first and s.manifest_name) "_" else "", shard, @tagName(sg.dtype), ne + @intFromBool(first and s.manifest_shape), sg.shape[0], sg.shape[1], p.begin + shift, p.end + shift });
        }
        try j.appendSlice(a, "]}");
    }
    try j.appendSlice(a, "]}");
    return j.toOwnedSlice(a);
}

/// The tiny model's config (`glm_moe_dsa.tinyConfigJson`), parsed with no release pinned (tests).
pub fn tinyConfig(a: std.mem.Allocator) !glm.Config {
    const text = try glm.tinyConfigJson(a, glm.tiny_quant);
    defer a.free(text);
    return glm.Config.parse(a, text, null, null);
}

pub const tmpRoot = @import("sdk").testing.tmpRoot;

/// One case of a GLM-5.3 bank's refusal table: the synthetic bank's perturbation, its refusal and words of its message.
pub fn RefusalCase(comptime M: type) type {
    return struct { s: M.Synth, err: anyerror, why: []const u8 };
}

/// A GLM-5.3 bank module's refusal table (`M`: its `Synth`, `writeSynth` and `Bank.open` over the tiny model): each
/// case's bank refused with its error and a message holding `why`, and a relative bank dir refused by name.
pub fn expectRefusals(comptime M: type, cases: []const RefusalCase(M)) !void {
    var c = try tinyConfig(testing.allocator);
    defer c.deinit(testing.allocator);
    for (cases) |cs| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const bin = try M.writeSynth(testing.allocator, testing.io, tmp.dir, &c, cs.s);
        defer testing.allocator.free(bin);
        var rbuf: [512]u8 = undefined;
        var diag: Diag = .{};
        const r = M.Bank.open(testing.allocator, testing.io, try tmpRoot(&tmp, &rbuf), &c, &diag);
        if (r) |ok| {
            var b = ok;
            b.deinit();
            std.debug.print("case {any}: opened\n", .{cs.s});
            return error.TestExpectedError;
        } else |e| {
            testing.expectEqual(cs.err, e) catch |x| {
                std.debug.print("case {any}: {s}\n", .{ cs.s, diag.message() });
                return x;
            };
            testing.expect(std.mem.indexOf(u8, diag.message(), cs.why) != null) catch |x| {
                std.debug.print("want \"{s}\" in \"{s}\"\n", .{ cs.why, diag.message() });
                return x;
            };
        }
    }
    var diag: Diag = .{};
    try testing.expectError(error.BankDirNotAbsolute, M.Bank.open(testing.allocator, testing.io, "packs/glm", &c, &diag));
}

/// The same synthetic records twice under one temporary directory (tests): a stream pack (`stream`: experts.bin) and a
/// snapshot bank (`pack`: its manifest over the shards in `snap`). `image` is experts.bin's.
pub const SynthPair = struct {
    tmp: std.testing.TmpDir,
    config: glm.Config,
    image: []u8,
    root_buf: [512]u8 = undefined,
    root_len: usize = 0,

    pub const Which = enum { stream, pack };

    pub fn init(s: Synth, sn: SnapSynth) !SynthPair {
        const a = testing.allocator;
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var c = try tinyConfig(a);
        errdefer c.deinit(a);
        inline for (.{ "stream", "pack", "snap" }) |d| try tmp.dir.createDir(testing.io, d, .default_dir);
        var stream = try tmp.dir.openDir(testing.io, "stream", .{});
        defer stream.close(testing.io);
        const image = try writeSynth(a, testing.io, stream, &c, .{ .bits = s.bits, .finite = s.finite });
        errdefer a.free(image);
        var snap = try tmp.dir.openDir(testing.io, "snap", .{});
        defer snap.close(testing.io);
        const text = try writeSnapshot(a, testing.io, snap, &c, image, sn);
        defer a.free(text);
        var pack = try tmp.dir.openDir(testing.io, "pack", .{});
        defer pack.close(testing.io);
        var ps = s;
        ps.snapshot = text;
        a.free(try writeSynth(a, testing.io, pack, &c, ps));
        var self: SynthPair = .{ .tmp = tmp, .config = c, .image = image };
        self.root_len = (try tmpRoot(&self.tmp, &self.root_buf)).len;
        return self;
    }

    pub fn deinit(self: *SynthPair) void {
        testing.allocator.free(self.image);
        self.config.deinit(testing.allocator);
        self.tmp.cleanup();
    }

    pub fn dirOf(self: *const SynthPair, which: Which, buf: []u8) []const u8 {
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ self.root_buf[0..self.root_len], @tagName(which) }) catch unreachable;
    }

    pub fn open(self: *const SynthPair, which: Which, diag: ?*Diag) !Bank {
        var buf: [600]u8 = undefined;
        return Bank.open(testing.allocator, testing.io, self.dirOf(which, &buf), &self.config, diag);
    }
};

/// A snapshot bank's clean synthetic manifest fields (`Synth` for `SynthPair.init`).
pub const snapshot_synth: Synth = .{ .format = snapshot_format, .sidecar_file = "" };

/// A synthetic bank (`writeSynth`) for the tiny model, opened from a temporary directory (tests).
pub const SynthBank = struct {
    tmp: std.testing.TmpDir,
    config: glm.Config,
    image: []u8,
    bank: Bank,

    pub fn open() !SynthBank {
        var tmp = std.testing.tmpDir(.{});
        errdefer tmp.cleanup();
        var c = try tinyConfig(testing.allocator);
        errdefer c.deinit(testing.allocator);
        const image = try writeSynth(testing.allocator, testing.io, tmp.dir, &c, .{});
        errdefer testing.allocator.free(image);
        var rbuf: [512]u8 = undefined;
        var diag: Diag = .{};
        const bank = Bank.open(testing.allocator, testing.io, try tmpRoot(&tmp, &rbuf), &c, &diag) catch |e| {
            std.debug.print("refused: {s}\n", .{diag.message()});
            return e;
        };
        return .{ .tmp = tmp, .config = c, .image = image, .bank = bank };
    }

    pub fn close(self: *SynthBank) void {
        self.bank.deinit();
        testing.allocator.free(self.image);
        self.config.deinit(testing.allocator);
        self.tmp.cleanup();
    }
};

comptime {
    sdk_ext.expert.assertBank(@This());
    sdk_ext.expert.checkTopology(n_components, gu_components);
}

test "glm bank: GLM-5.3's record: nine segments of 21,233,664 B, the gate/up span 14,155,776 B, 4096-aligned as is" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const segs = layerSegments(4, 6144, 2048).?;
    try testing.expectEqual(@as(u64, 21_233_664), logicalBytes(&segs));
    try testing.expectEqual(@as(u64, 21_233_664), recordBytes(logicalBytes(&segs)));
    try testing.expectEqual(@as(u64, 14_155_776), segs[gu_components].offset);
    try testing.expectEqualSlices(u64, &.{ 2048, 768 }, segs[0].shape[0..2]);
    try testing.expectEqualSlices(u64, &.{ 2048, 96 }, segs[1].shape[0..2]);
    try testing.expectEqual(@as(u64, 6_291_456), segs[0].length);
    try testing.expectEqual(@as(u64, 393_216), segs[2].length);
    try testing.expectEqualSlices(u64, &.{ 6144, 256 }, segs[6].shape[0..2]);
    try testing.expectEqualSlices(u64, &.{ 6144, 32 }, segs[8].shape[0..2]);
    // 75 layers x 256 experts: the 407.7 GB bank.
    try testing.expectEqual(@as(u64, 407_686_348_800), 75 * 256 * recordBytes(logicalBytes(&segs)));
    // 3 bits (the mixed-3_6 build's experts): 16.5 MB records.
    const s3 = layerSegments(3, 6144, 2048).?;
    try testing.expectEqual(@as(u64, 4_718_592 * 3 + 393_216 * 6), logicalBytes(&s3));
    try testing.expect(layerSegments(4, 6100, 2048) == null);
}

test "glm bank: a clean synthetic bank opens: offsets, spans and digests from its manifest" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var sb = try SynthBank.open();
    defer sb.close();
    const b = &sb.bank;
    try testing.expectEqual(@as(usize, 4), b.layers.len);
    try testing.expectEqual(@as(u32, 16), b.n_experts);
    try testing.expectEqual(@as(u32, 1), b.layers[0].model_layer);
    try testing.expectEqual(@as(u32, 4), b.layers[3].model_layer);
    // hidden 128, inter 64, 4 bits: 3 x (4096 + 2 x 256) = 13,824 logical bytes in 16 KiB records.
    try testing.expectEqual(@as(u64, 13_824), b.layers[0].logical_bytes);
    try testing.expectEqual(@as(u64, 16_384), b.layers[0].record_bytes);
    try testing.expectEqual(@as(u64, (16 + 5) * 16_384), b.recordOffset(1, 5));
    try testing.expectEqual(Spans{ .gu_offset = (16 + 5) * 16_384, .down_offset = (16 + 5) * 16_384 + 9216 }, b.spans(1, 5));
    try testing.expectEqual(@as(u64, sb.image.len), b.sidecar.size);
    for (0..4) |l| for (0..16) |e| {
        const off = b.recordOffset(@intCast(l), @intCast(e));
        var d: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(sb.image[off..][0..13_824], &d, .{});
        try testing.expectEqualSlices(u8, &d, b.digest(@intCast(l), @intCast(e)));
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const p = try b.peek(arena.allocator());
    try testing.expectEqual(@as(?quant.Priority, .generic), quant.GatherQmm.claims(&p, null));
    var qd: Diag = .{};
    try testing.expectEqual(quant.GatherQmm.Params{ .mode = .affine, .bits = 4, .group_size = 64 }, try quant.GatherQmm.params(&p, .{ .hidden = 128, .inter = 64, .top_k = 8, .n_layers = 4, .act = .swiglu, .input = .bfloat16 }, &qd));
}

test "glm bank: every rule of the pack's contract refuses by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    try expectRefusals(@This(), &.{
        .{ .s = .{ .no_manifest = true }, .err = error.ManifestMissing, .why = "not found" },
        .{ .s = .{ .format = "mlx-stream-expert-manifest-affine-v2" }, .err = error.ManifestFormat, .why = "format" },
        .{ .s = .{ .mode = "mxfp4" }, .err = error.QuantNotImplemented, .why = "mxfp4" },
        .{ .s = .{ .bits = 8 }, .err = error.QuantNotImplemented, .why = "8 bits" },
        .{ .s = .{ .group_size = 32 }, .err = error.QuantNotImplemented, .why = "group 32" },
        .{ .s = .{ .hidden_delta = 64 }, .err = error.DimsMismatch, .why = "hidden 192" },
        .{ .s = .{ .layer_index_delta = 1 }, .err = error.LayerGeometry, .why = "layer entry 1" },
        .{ .s = .{ .seg_len_delta = 2 }, .err = error.LayerGeometry, .why = "segment 4" },
        .{ .s = .{ .base_delta = 4096 }, .err = error.LayerGeometry, .why = "logical / record / base" },
        .{ .s = .{ .sidecar_alignment = 512 }, .err = error.SidecarGeometry, .why = "alignment" },
        .{ .s = .{ .sidecar_size_delta = 4096 }, .err = error.SidecarGeometry, .why = "sidecar size" },
        .{ .s = .{ .sidecar_file = "../experts.bin" }, .err = error.SidecarGeometry, .why = "plain file name" },
        .{ .s = .{ .drop_record = true }, .err = error.RecordCount, .why = "records" },
        .{ .s = .{ .dup_record = true }, .err = error.RecordDuplicate, .why = "duplicated" },
        .{ .s = .{ .record_offset_delta = 4096 }, .err = error.RecordGeometry, .why = "record (2, 2)" },
        .{ .s = .{ .bad_sha = true }, .err = error.RecordSha256, .why = "sha256" },
        .{ .s = .{ .all_pass = false }, .err = error.ParityNotPassed, .why = "all_pass" },
        .{ .s = .{ .truncate_file = true }, .err = error.SidecarGeometry, .why = "experts.bin is" },
    });
}

test "glm bank: the bank of a config with other dims is refused at its dims" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try tinyConfig(testing.allocator);
    defer c.deinit(testing.allocator);
    const bin = try writeSynth(testing.allocator, testing.io, tmp.dir, &c, .{});
    defer testing.allocator.free(bin);
    var other = c;
    other.n_routed_experts = 32;
    var rbuf: [512]u8 = undefined;
    var diag: Diag = .{};
    try testing.expectError(error.DimsMismatch, Bank.open(testing.allocator, testing.io, try tmpRoot(&tmp, &rbuf), &other, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "16 experts") != null);
}

/// The stream over this bank (`sdk_ext.expert.stream.StreamOf`): the same code the EXL3 bank streams through.
pub const Stream = sdk_ext.expert.stream.StreamOf(@This(), false);

test "glm bank: the stream serves every routed id from a slot holding its record, the pre-read staging sized from the bank" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var sb = try SynthBank.open();
    defer sb.close();
    const b = &sb.bank;
    const page = std.heap.pageSize();
    try testing.expectEqual(std.mem.alignForward(u64, 9216, page) + page, Stream.stagingBytes(b));
    const s = try Stream.Stream.init(testing.allocator, b, .{ .rows = &.{ 4, 6, 3, 5 }, .max_route_ids = 16, .transient_rows = 32, .wide_depth = 2, .staging_from_bank = true, .lookahead = .{ .budget = 2 }, .pool = .{ .workers = 2, .tickets = 256 } });
    defer s.deinit();
    var rng = std.Random.DefaultPrng.init(53);
    var ids: [16]u16 = undefined;
    for (0..60) |step| {
        const l: u32 = @intCast(step % 4);
        const n = 1 + rng.random().uintLessThan(usize, ids.len);
        var k: usize = 0;
        while (k < n) {
            const e = rng.random().uintLessThan(u16, 16);
            if (std.mem.indexOfScalar(u16, ids[0..k], e) == null) {
                ids[k] = e;
                k += 1;
            }
        }
        const r = try s.serve(l, ids[0..n]);
        try s.expectServed(r, ids[0..n], sb.image);
        s.release(r);
    }
    try s.flush();
}

test "glm bank: the preload fills the prompt rows; a later prompt finds the residents a decode left (shrink's keep)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var sb = try SynthBank.open();
    defer sb.close();
    const b = &sb.bank;
    for ([_]Stream.Residents{ .keep, .forget }) |residents| {
        const s = try Stream.Stream.init(testing.allocator, b, .{ .rows = &.{ 4, 6, 3, 5 }, .max_route_ids = 16, .transient_rows = 32, .wide_depth = 2, .staging_from_bank = true, .pool = .{ .workers = 2, .tickets = 256 }, .transient_release = true });
        defer s.deinit();
        var order: [16]u16 = undefined;
        for (&order, 0..) |*e, i| e.* = @intCast(15 - i);
        const fill = struct {
            fn f(o: []const u16, _: u32) []const u16 {
                return o;
            }
        }.f;
        // Each layer's rows take the first experts of the order, read and landed.
        try testing.expectEqual(@as(u64, 4 + 6 + 3 + 5), try s.preload(@as([]const u16, &order), fill));
        for ([_]u32{ 4, 6, 3, 5 }, 0..) |rows, l| for (order[0..rows]) |e| {
            try testing.expect(s.layers[l].policy.slotOf(e) != null);
        };
        // A prompt route of the preloaded experts reads nothing.
        const st0 = s.stats();
        var r = try s.route(1, order[0..6], &.{});
        try testing.expectEqual(@as(u32, 6), r.plan.n_hits);
        s.release(r);
        try s.flush();
        try testing.expectEqual(st0.expert_bytes_read, s.stats().expert_bytes_read);
        // A decode and the return to the prompt phase: the prompt rows' residents stay only under `keep`.
        _ = try s.releaseTransient();
        try s.grow(&.{ 6, 8, 5, 7 });
        _ = try s.shrink(&.{ 4, 6, 3, 5 }, residents);
        _ = try s.regrowTransient();
        r = try s.route(1, order[0..6], &.{});
        try testing.expectEqual(@as(u32, if (residents == .keep) 6 else 0), r.plan.n_hits);
        for (0..r.n_parts) |p| {
            try s.waitGu(r, @intCast(p));
            try s.waitDown(r, @intCast(p));
        }
        s.release(r);
        try s.flush();
    }
}

test "glm snapshot bank: the snapshot.dir rule: at most two leading .. and then names" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    for ([_][]const u8{ "snap", "../snap", "../../mlx-community/GLM-5.3-4bit", "a/b/c" }) |d| try testing.expect(snapshotDirOk(d));
    for ([_][]const u8{ "", "/abs/snap", "../../../snap", "..", "../..", "a/../b", "./snap", "snap/", "a//b", "../../a/../../b" }) |d| try testing.expect(!snapshotDirOk(d));
}

test "glm snapshot bank: a clean snapshot bank opens as the stream pack of the same records: its layout, offsets, sizes and digests; the stream serves every expert of every layer from the shards' bytes; its extent file is in the bill's geometry" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var sp = try SynthPair.init(snapshot_synth, .{});
    defer sp.deinit();
    var diag: Diag = .{};
    var want = try sp.open(.stream, &diag);
    defer want.deinit();
    var b = sp.open(.pack, &diag) catch |e| {
        std.debug.print("refused: {s}\n", .{diag.message()});
        return e;
    };
    defer b.deinit();
    try testing.expectEqual(want.sidecar.size, b.sidecar.size);
    try testing.expectEqualSlices(Layer, want.layers, b.layers);
    try testing.expectEqualSlices([32]u8, want.digests, b.digests);
    try testing.expect(b.extents != null and want.extents == null and b.shards.len == snapshot_shards);
    for (0..4) |l| for (0..16) |e| try testing.expectEqual(want.spans(@intCast(l), @intCast(e)), b.spans(@intCast(l), @intCast(e)));
    // The bill's view, from the manifest alone or the opened bank: 4 layers x 16 experts x 9 segments, the widest 4,096 B.
    var g = b.geometryOf();
    try testing.expectEqual(@as(u64, 576), g.extents);
    try testing.expectEqual(@as(u64, 4096), g.extent_widest);
    try testing.expectEqual(@as(u64, 0), want.geometryOf().extents);
    var dbuf: [600]u8 = undefined;
    const from_manifest = try Bank.geometry(testing.allocator, testing.io, sp.dirOf(.pack, &dbuf), &sp.config, &diag);
    defer testing.allocator.free(from_manifest.layers);
    g.layers = from_manifest.layers;
    try testing.expectEqual(from_manifest, g);
    const s = try Stream.Stream.init(testing.allocator, &b, .{ .rows = &.{ 4, 6, 3, 5 }, .max_route_ids = 16, .transient_rows = 32, .wide_depth = 2, .staging_from_bank = true, .pool = .{ .workers = 2, .tickets = 256 } });
    defer s.deinit();
    var ids: [16]u16 = undefined;
    for (&ids, 0..) |*e, i| e.* = @intCast((i * 7 + 3) % 16);
    for (0..4) |l| {
        const r = try s.serve(@intCast(l), &ids);
        try s.expectServed(r, &ids, sp.image);
        s.release(r);
    }
    try s.flush();
    try testing.expectEqual(@as(u64, 4 * 16 * 13_824), s.stats().expert_bytes_read);
}

/// What one scripted life of a stream leaves: the sha256 of every slot row it holds after each stage, and its counters.
const Life = struct { rows: [6][32]u8, stats: [6]u64 };

/// A stream over `b` through fixed routes: the preload, a prompt lane with read-ahead seeds and misses, the phase
/// change, a decode lane of top-8 routes with the lookahead and the pre-read (its reads waited on the host, or under
/// event gates), the return to the prompt phase and a prompt over the residents kept. Every route's ids are served
/// from rows holding `image`'s records.
fn scriptedLife(b: *const Bank, image: []const u8, gated: bool) !Life {
    const S = Stream.Stream;
    const s = try S.init(testing.allocator, b, .{ .rows = &.{ 4, 6, 3, 5 }, .max_route_ids = 16, .transient_rows = 32, .wide_depth = 2, .transient_release = true, .records_per_part = 2, .staging_from_bank = true, .lookahead = .{ .budget = 2 }, .event = if (gated) .{} else null, .pool = .{ .workers = 2, .tickets = 256 } });
    defer s.deinit();
    var life: Life = undefined;
    const snap = struct {
        fn f(st: *S) [32]u8 {
            var h = std.crypto.hash.sha2.Sha256.init(.{});
            for (st.layers) |*ls| {
                for (0..ls.base.rows) |r| for (0..n_components) |c| h.update(ls.base.row(@enumFromInt(c), @intCast(r)));
                if (ls.ext) |*x| for (0..x.rows) |r| for (0..n_components) |c| h.update(x.row(@enumFromInt(c), @intCast(r)));
            }
            if (!st.transient_released) for (0..st.transient.rows) |r| for (0..n_components) |c| h.update(st.transient.row(@enumFromInt(c), @intCast(r)));
            var d: [32]u8 = undefined;
            h.final(&d);
            return d;
        }
    }.f;
    const pick = struct {
        fn f(rnd: std.Random, out: []u16, n: usize) []u16 {
            var k: usize = 0;
            while (k < n) {
                const e = rnd.uintLessThan(u16, 16);
                if (std.mem.indexOfScalar(u16, out[0..k], e) == null) {
                    out[k] = e;
                    k += 1;
                }
            }
            return out[0..n];
        }
    }.f;
    var rng = std.Random.DefaultPrng.init(531);
    var ids_buf: [16]u16 = undefined;
    var seed_buf: [16]u16 = undefined;
    var scores: [16]f32 = undefined;
    var order: [16]u16 = undefined;
    for (&order, 0..) |*e, i| e.* = @intCast(15 - i);
    const fill = struct {
        fn f(o: []const u16, _: u32) []const u16 {
            return o;
        }
    }.f;
    try testing.expectEqual(@as(u64, 4 + 6 + 3 + 5), try s.preload(@as([]const u16, &order), fill));
    life.rows[0] = snap(s);
    for (0..2) |round| {
        // The prompt lane: each layer's seed read ahead, then a route of up to 12 ids over its 3 to 6 rows.
        for (0..12) |step| {
            const l: u32 = @intCast(step % 4);
            const ids = pick(rng.random(), &ids_buf, 1 + rng.random().uintLessThan(usize, 12));
            try s.readAheadSeed(l, pick(rng.random(), &seed_buf, 4));
            try s.seedPrefill(l, ids);
            const r = try s.route(l, ids, &.{});
            for (0..r.n_parts) |p| {
                try s.waitGu(r, @intCast(p));
                try s.waitDown(r, @intCast(p));
            }
            try s.expectServed(r, ids, image);
            s.release(r);
        }
        try s.flush();
        life.rows[1 + 3 * round] = snap(s);
        if (round == 1) break;
        _ = try s.releaseTransient();
        try s.grow(&.{ 6, 8, 5, 7 });
        life.rows[2] = snap(s);
        // The decode lane: top-8 of 16 over 5 to 8 rows (misses, evictions, loads into the window), the next layer's
        // scores for the lookahead.
        for (0..48) |step| {
            const l: u32 = @intCast(step % 4);
            const ids = pick(rng.random(), &ids_buf, routed_top_k);
            for (&scores) |*x| x.* = rng.random().float(f32);
            const r = try s.route(l, ids, &scores);
            if (gated) {
                _ = try s.gate(r);
                for (0..r.n_parts) |p| try s.waitDown(r, @intCast(p));
            } else for (0..r.n_parts) |p| {
                try s.waitGu(r, @intCast(p));
                try s.waitDown(r, @intCast(p));
            }
            try s.expectServed(r, ids, image);
            s.release(r);
            try s.flush();
        }
        life.rows[3] = snap(s);
        _ = try s.shrink(&.{ 4, 6, 3, 5 }, .keep);
        _ = try s.regrowTransient();
    }
    life.rows[5] = snap(s);
    const st = s.stats();
    life.stats = .{ st.route_calls, st.expert_cache_hits, st.expert_cache_misses, st.expert_cache_evictions, st.persistent_loads, st.transient_loads };
    try testing.expect(st.expert_cache_misses > 0 and st.expert_cache_evictions > 0 and st.transient_loads > 0 and st.spec_issued > 0);
    return life;
}

test "glm snapshot bank: a stream's whole life leaves every slot row as on the stream pack, bit for bit: the preload, the prompt lane's read-ahead and misses, the grow, the decode lane's misses, evictions, lookahead and pre-read on host waits and under event gates, the prompt after it" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var sp = try SynthPair.init(snapshot_synth, .{});
    defer sp.deinit();
    for ([_]bool{ false, true }) |gated| {
        var lives: [2]Life = undefined;
        for ([_]SynthPair.Which{ .stream, .pack }, &lives) |which, *life| {
            var b = try sp.open(which, null);
            defer b.deinit();
            life.* = try scriptedLife(&b, sp.image, gated);
        }
        try testing.expectEqual(lives[0].stats, lives[1].stats);
        for (lives[0].rows, lives[1].rows, 0..) |x, y, stage| testing.expectEqualSlices(u8, &x, &y) catch |e| {
            std.debug.print("stage {d} (gated {}): the slot rows differ\n", .{ stage, gated });
            return e;
        };
        // The stages changed the rows: the comparison is of six different images.
        for (1..6) |i| if (i != 5) try testing.expect(!std.mem.eql(u8, &lives[0].rows[i - 1], &lives[0].rows[i]));
    }
}

test "glm snapshot bank: every rule of the snapshot source refuses by name: a cut, missing or linked shard, an offset, dtype or shape that is not the shard header's, a directory outside the rule" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const Case = struct { s: Synth = snapshot_synth, sn: SnapSynth = .{}, err: anyerror, why: []const u8 };
    const cases = [_]Case{
        .{ .sn = .{ .cut_shard = true }, .err = error.SnapshotShardSize, .why = "model-00002-of-00003.safetensors is" },
        .{ .sn = .{ .cut_shard = true, .sized_as_cut = true }, .err = error.SnapshotGeometry, .why = "past model-00002-of-00003.safetensors's" },
        .{ .sn = .{ .missing_shard = true }, .err = error.SnapshotShardMissing, .why = "model-00003-of-00003.safetensors: not found" },
        .{ .sn = .{ .symlink_shard = true }, .err = error.SnapshotShardSymlink, .why = "model-00001-of-00003.safetensors is a symlink" },
        .{ .sn = .{ .shift_offset = 64 }, .err = error.SnapshotTensor, .why = "model.layers.2.mlp.switch_mlp.up_proj.weight: data offsets" },
        .{ .sn = .{ .wrong_shard = true }, .err = error.SnapshotTensor, .why = "model.layers.2.mlp.switch_mlp.up_proj.weight: not in the header" },
        .{ .sn = .{ .data_start_less = 8 }, .err = error.SnapshotShardHeader, .why = "its data starts at" },
        .{ .sn = .{ .header_dtype = true }, .err = error.SnapshotTensor, .why = "model.layers.2.mlp.switch_mlp.gate_proj.scales: F16" },
        .{ .sn = .{ .header_shape = true }, .err = error.SnapshotTensor, .why = "model.layers.2.mlp.switch_mlp.down_proj.weight: U32" },
        .{ .sn = .{ .header_lacks = true }, .err = error.SnapshotTensor, .why = "model.layers.2.mlp.switch_mlp.up_proj.biases: not in the header" },
        .{ .sn = .{ .manifest_name = true }, .err = error.SnapshotGeometry, .why = "snapshot layer 2 tensor 0" },
        .{ .sn = .{ .manifest_shape = true }, .err = error.SnapshotGeometry, .why = "model.layers.2.mlp.switch_mlp.gate_proj.weight is U32" },
        .{ .sn = .{ .shard_name = "../snap/model-00001-of-00003.safetensors" }, .err = error.SnapshotGeometry, .why = "is not a plain file name" },
        .{ .sn = .{ .dir = "../../../snap" }, .err = error.SnapshotDir, .why = "snapshot.dir \"../../../snap\"" },
        .{ .sn = .{ .dir = "../pack/../snap" }, .err = error.SnapshotDir, .why = "snapshot.dir" },
        .{ .sn = .{ .dir = "/tmp/snap" }, .err = error.SnapshotDir, .why = "snapshot.dir" },
        .{ .sn = .{ .dir = "../gone" }, .err = error.SnapshotShardMissing, .why = "not found" },
        .{ .s = .{ .format = snapshot_format, .sidecar_file = "experts.bin" }, .err = error.SidecarGeometry, .why = "a snapshot bank names sidecar file" },
        .{ .s = .{ .format = format, .sidecar_file = "" }, .err = error.ManifestFormat, .why = "with a snapshot object" },
        .{ .s = .{ .format = snapshot_format, .sidecar_file = "", .all_pass = false }, .err = error.ParityNotPassed, .why = "all_pass" },
        .{ .s = .{ .format = snapshot_format, .sidecar_file = "", .record_offset_delta = 4096 }, .err = error.RecordGeometry, .why = "record (2, 2)" },
    };
    for (cases) |cs| {
        var sp = try SynthPair.init(cs.s, cs.sn);
        defer sp.deinit();
        var diag: Diag = .{};
        if (sp.open(.pack, &diag)) |ok| {
            var b = ok;
            b.deinit();
            std.debug.print("case {any}: opened\n", .{cs.sn});
            return error.TestExpectedError;
        } else |e| {
            testing.expectEqual(cs.err, e) catch |x| {
                std.debug.print("case {any}: {s}\n", .{ cs.sn, diag.message() });
                return x;
            };
            testing.expect(std.mem.indexOf(u8, diag.message(), cs.why) != null) catch |x| {
                std.debug.print("want \"{s}\" in \"{s}\"\n", .{ cs.why, diag.message() });
                return x;
            };
        }
    }
    // The snapshot format with no snapshot object, and a record with no digest in a stream pack's manifest.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var c = try tinyConfig(testing.allocator);
    defer c.deinit(testing.allocator);
    testing.allocator.free(try writeSynth(testing.allocator, testing.io, tmp.dir, &c, .{ .format = snapshot_format }));
    var rbuf: [512]u8 = undefined;
    var diag: Diag = .{};
    try testing.expectError(error.ManifestFormat, Bank.open(testing.allocator, testing.io, try tmpRoot(&tmp, &rbuf), &c, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "without a snapshot object") != null);
}

// GLM53_PACK_PAIR=<affine pack>,<snapshot bank>: both made by scripts/glm53_pack.py from one snapshot.
test "glm snapshot bank: the converter's two packs of one snapshot read the same: every record through the stream holds the manifest's sha256, from experts.bin and from the shards (GLM53_PACK_PAIR)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const spec = env.span(.GLM53_PACK_PAIR) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const comma = std.mem.indexOfScalar(u8, spec, ',') orelse return error.PackPair;
    const dirs = [2][]const u8{ spec[0..comma], spec[comma + 1 ..] };
    var diag: Diag = .{};
    errdefer std.debug.print("refused: {s}\n", .{diag.message()});
    var c = try glm.Config.load(a, testing.io, dirs[0], null, &diag);
    defer c.deinit(a);
    var read: [2]u64 = .{ 0, 0 };
    for (dirs, &read, 0..) |dir, *n, i| {
        var b = try Bank.open(a, testing.io, dir, &c, &diag);
        defer b.deinit();
        try testing.expectEqual(i == 1, b.extents != null);
        const rows = try a.alloc(u32, b.layers.len);
        defer a.free(rows);
        @memset(rows, b.n_experts);
        const s = try Stream.Stream.init(a, &b, .{ .rows = rows, .max_route_ids = 8, .transient_rows = 8, .staging_from_bank = true, .pool = .{ .workers = 4, .tickets = 256 } });
        defer s.deinit();
        var ids: [8]u16 = undefined;
        for (0..b.layers.len) |l| {
            var e: u32 = 0;
            while (e < b.n_experts) {
                const k = @min(ids.len, b.n_experts - e);
                for (ids[0..k], 0..) |*id, j| id.* = @intCast(e + j);
                const r = try s.serve(@intCast(l), ids[0..k]);
                for (ids[0..k], r.plan.slotsOf()) |id, slot| {
                    var h = std.crypto.hash.sha2.Sha256.init(.{});
                    for (b.layers[l].segments, 0..) |sg, cc| h.update(s.slotRow(@intCast(l), slot, @enumFromInt(cc))[0..sg.length]);
                    var d: [32]u8 = undefined;
                    h.final(&d);
                    try testing.expectEqualSlices(u8, b.digest(@intCast(l), id), &d);
                }
                s.release(r);
                try s.flush();
                e += k;
            }
        }
        n.* = s.stats().expert_bytes_read;
    }
    try testing.expect(read[0] > 0);
    try testing.expectEqual(read[0], read[1]);
    std.debug.print("glm snapshot bank: GLM53_PACK_PAIR: {d} B of records read from each pack, every record its manifest's sha256\n", .{read[0]});
}

/// `GLM-SNAP-OPEN REFUSED: <name>: <message>` on its own line; returns the test's failure.
fn snapOpenRefused(name: []const u8, comptime fmt: []const u8, args: anytype) error{SnapOpenRefused} {
    std.debug.print("\nGLM-SNAP-OPEN REFUSED: {s}: " ++ fmt ++ "\n", .{name} ++ args);
    return error.SnapOpenRefused;
}

// GLM53_SNAP_OPEN=<absolute pack dir>: host only (no MLX array), everything opened read-only, nothing written.
test "glm snapshot bank: the pack at GLM53_SNAP_OPEN opens through every check of the module's bank open, and the first, middle and last expert of every routed layer read through the extent file hold the manifest's sha256 (GLM-SNAP-OPEN OK / REFUSED)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const dir = env.span(.GLM53_SNAP_OPEN) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const t0 = std.Io.Timestamp.now(testing.io, .awake);
    var diag: Diag = .{};
    var c = glm.Config.load(a, testing.io, dir, null, &diag) catch |e| return snapOpenRefused(@errorName(e), "{s}", .{diag.message()});
    defer c.deinit(a);
    var b = Bank.open(a, testing.io, dir, &c, &diag) catch |e| return snapOpenRefused(@errorName(e), "{s}", .{diag.message()});
    defer b.deinit();
    if (b.extents == null) return snapOpenRefused("NotSnapshotBank", "{s} holds a stream pack (experts.bin), not a snapshot bank", .{dir});
    var widest: u64 = 0;
    for (b.layers) |l| widest = @max(widest, l.logical_bytes);
    const buf = try std.heap.page_allocator.alloc(u8, @intCast(widest));
    defer std.heap.page_allocator.free(buf);
    // The pool's own read: a record's gate/up and down ranges through the extent file into the one record's buffer.
    const pool = expert_io.Pool.start(a, .{ .workers = 2, .staging_bytes = Stream.stagingBytes(&b), .tickets = 64 }) catch |e| return snapOpenRefused(@errorName(e), "the read pool did not start", .{});
    defer pool.stop();
    const picks = [3]u32{ 0, b.n_experts / 2 -| 1, b.n_experts - 1 };
    var records: u64 = 0;
    var bytes: u64 = 0;
    for (b.layers, 0..) |l, li| for (picks, 0..) |e, pi| {
        if (std.mem.indexOfScalar(u32, picks[0..pi], e) != null) continue;
        const want = b.digest(@intCast(li), e);
        if (std.mem.allEqual(u8, want, 0)) return snapOpenRefused("RecordSha256Null", "record (layer {d}, expert {d}) has no sha256 in the manifest (convert with --verify all)", .{ l.model_layer, e });
        var rows: [1]Records.Rows = undefined;
        var lens: Records.Rows = undefined;
        for (l.segments, &rows[0], &lens) |sg, *row, *len| {
            row.* = @intFromPtr(buf.ptr) + sg.offset;
            len.* = sg.length;
        }
        const sp = b.spans(@intCast(li), e);
        const first = Records.submit(pool, b.sidecar, &.{sp.gu_offset}, &.{sp.down_offset}, &rows, &lens) catch |err| return snapOpenRefused(@errorName(err), "record (layer {d}, expert {d}): the read was not queued", .{ l.model_layer, e });
        pool.wait(first, 2, 120 * std.time.ns_per_s) catch return snapOpenRefused("RecordReadTimeout", "record (layer {d}, expert {d}): no read in 120 s", .{ l.model_layer, e });
        const down_at = l.segments[gu_components].offset;
        for ([2]u64{ down_at, l.logical_bytes - down_at }, 0..) |n, k| {
            const r = pool.result(first + @as(u32, @intCast(k)));
            if (r.status != .ok or r.payload != @as(i64, @intCast(n)))
                return snapOpenRefused("RecordRead", "record (layer {d}, expert {d}) {s} range: status {t}, {d} of {d} B, errno {d}", .{ l.model_layer, e, if (k == 0) "gate/up" else "down", r.status, r.payload, n, r.errno });
        }
        var got: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(buf[0..@intCast(l.logical_bytes)], &got, .{});
        if (!std.mem.eql(u8, &got, want)) return snapOpenRefused("RecordSha256Mismatch", "record (layer {d}, expert {d}) read through the extent file is sha256 {x}, the manifest's {x}", .{ l.model_layer, e, &got, want });
        records += 1;
        bytes += l.logical_bytes;
    };
    const secs = @as(f64, @floatFromInt(t0.untilNow(testing.io, .awake).nanoseconds)) / 1e9;
    std.debug.print("\nGLM-SNAP-OPEN OK: {s}: snapshot {s}, {d} shards opened, {d} tensors checked against their shard headers, {d} extents, {d} records read and equal to the manifest's sha256 (experts {d}, {d}, {d} of {d} routed layers), {d} B read, {d:.1} s\n", .{ dir, b.sidecar_path, b.shards.len, b.layers.len * n_components, b.layers.len * @as(u64, b.n_experts) * n_components, records, picks[0], picks[1], picks[2], b.layers.len, bytes, secs });
}
