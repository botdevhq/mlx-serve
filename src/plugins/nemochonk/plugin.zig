//! NemoChonk (Mistral Large 5) plugin table: Nano 95B (MXFP8 spine, MXFP4 experts, score-space router bias)
//! and Flash 422B (BF16 spine, MXFP4 experts, logit-space router bias, bounded GDP decay).
//! 3-stream wide residual trunk with Rank-3 Householder GDP linear attention, NoPE DSA sparse MQA,
//! dense clamped-ReLU^2 FFN, Latent Shortcut MoE, and depth-3 MTP speculative head.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const weights_load = @import("../../sdk/weights/load.zig");
const sdk_bill = @import("../../sdk/bill/prefill.zig");
pub const config = @import("config.zig");
pub const kernels = @import("kernels.zig");
pub const prefill_kernels = @import("prefill_kernels.zig");
pub const bg4_v3 = @import("bg4_v3.zig");
pub const trunk = @import("trunk.zig");
pub const fwd = @import("forward.zig");
pub const head = @import("head.zig");
pub const fixture = @import("fixture.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load,
    .unload = &unload,
    .forward = &forward,
    .cache = &.{ .layout = &layout },
    .weights = &.{ .resident_bytes = &residentBytes },
    .spec = &.{ .trunk_weight = &trunk.trunkWeight, .head = &head.hooks },
    .passes = &.{ .widest = &passWidest, .chunk = &passChunk },
};

const Verdict = abi.Verdict;
const Array = mlx.mlx_array;
const gpa = std.heap.c_allocator;

pub fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    const c = config.of(p);
    const first: u32 = if (span) |s| s.first else 0;
    const count: u32 = if (span) |s| s.count else c.num_blocks;
    const n = @min(count, cap);
    for (out[0..n], first..) |*l, bi| {
        const blk = c.blocks[bi];
        l.* = if (blk.is_linear)
            .{ .kind = .linear }
        else
            .{
                .kind = .full,
                .nope = true,
                .kv_heads = c.num_key_value_heads,
                .k_dim = c.head_dim + if (blk.has_indexer) c.dsa_index_head_dim else 0,
                .v_dim = c.head_dim,
            };
    }
    return n;
}

fn attnKeys(p: *const abi.Parsed, seq: u64) callconv(.c) u64 {
    const c = config.of(p);
    return @min(seq, c.dsa_topk);
}

fn prefillBytes(p: *const abi.Parsed, seq: u64, chunk: u32, kv_bits: u8, warm: u64) callconv(.c) u64 {
    const c = config.of(p);
    const fwd_rows: u64 = @min(@as(u64, chunk), @max(seq, 1));
    const eff_kv_bits: u64 = if (kv_bits == 0) 16 else kv_bits;
    const kv_bytes: u64 = (seq -| warm) * sdk_bill.kvBytesPerTokenAtBits(c.kvBytesPerToken(), eff_kv_bits);
    const ssm_bytes: u64 = c.ssmCheckpointBytes();

    const held_per_tok: u64 = 2 * @as(u64, c.num_residual_streams) * c.hidden_size * 2;
    const gdp_in_dim: u64 = if (c.gdpLayerCount() > 0)
        @as(u64, c.gdp_n_heads) * (@as(u64, c.gdp_qk_head_dim) + (@as(u64, c.gdp_qk_head_dim) + c.gdp_v_head_dim) * c.gdp_num_householder + 1 + c.gdp_num_householder + c.gdp_v_head_dim)
    else
        0;
    const gdp_per_tok: u64 = 4 * gdp_in_dim * 2;
    const dsa_per_tok: u64 = if (c.attnLayerCount() > 0)
        @as(u64, c.num_attention_heads) * c.head_dim * 4 + @as(u64, c.dsa_topk) * 4
    else
        0;
    const moe_per_tok: u64 = if (c.has_moe) blk: {
        const topk: u64 = @max(@as(u64, c.num_experts_per_tok), 1);
        const u: u64 = c.moe_intermediate_size;
        const l: u64 = if (c.moe_latent_size > 0) c.moe_latent_size else c.hidden_size;
        const shared: u64 = @as(u64, c.num_shared_experts) * u * 4;
        break :blk shared + topk * (u * 3 + l * 4);
    } else @as(u64, c.intermediate_size) * 6;
    const per_tok: u64 = held_per_tok + 2 * (@max(gdp_per_tok, dsa_per_tok) + moe_per_tok);
    // DSA indexer sub-chunks neg_scores to <= 64 MiB + sort/topk scratch.
    const dsa_cap: u64 = if (c.attnLayerCount() > 0) 128 * 1024 * 1024 else 0;
    const gross: u64 = kv_bytes + ssm_bytes + fwd_rows * per_tok + dsa_cap + sdk_bill.PREFILL_RUNTIME_FLOOR_BYTES;
    return gross * 5 / 4;
}

fn passWidest(p: *const abi.Parsed, budget: u64, context: u64, explicit: u32, ladder: u32) callconv(.c) u32 {
    _ = ladder;
    if (explicit > 0) return explicit;
    const rungs = [_]u32{ 4096, 2048, 1024, 512 };
    for (rungs) |w| {
        const capped: u32 = @intCast(@min(@as(u64, w), @max(context, 1)));
        if (prefillBytes(p, capped, capped, 0, 0) <= budget) return capped;
    }
    return 512;
}

fn passChunk(_: *const abi.Parsed, rows: u64, widest: u32) callconv(.c) u32 {
    if (widest == 0) return 0;
    if (rows <= widest) return @intCast(@max(rows, 1));
    return widest;
}

fn bill(p: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    const c = config.of(p);
    out.* = .{
        .kv_per_token = c.kvBytesPerToken(),
        .ssm_checkpoint = c.ssmCheckpointBytes(),
        .prefill_attn_keys = &attnKeys,
        .prefill_bytes = &prefillBytes,
    };
}

fn skippedWeightBytes(alloc: std.mem.Allocator, dir_path: []const u8, keep_vision: bool) !u64 {
    if (dir_path.len == 0) return 0;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.Io.Threaded.global_single_threaded.io();
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{}) catch |e|
        return if (e == error.NotDir or e == error.FileNotFound) 0 else e;
    defer dir.close(io);

    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    var weight_map: ?std.json.ObjectMap = null;
    if (dir.readFileAlloc(io, "model.safetensors.index.json", a, .limited(64 << 20))) |raw| {
        if (std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{})) |idx| {
            if (idx == .object) if (idx.object.get("weight_map")) |wm| if (wm == .object) {
                weight_map = wm.object;
                for (wm.object.values()) |v| if (v == .string) try files.put(a, v.string, {});
            };
        } else |_| {}
    } else |_| {}
    if (files.count() == 0) try files.put(a, "model.safetensors", {});

    var skipped: u64 = 0;
    for (files.keys()) |name| {
        const f = dir.openFile(io, name, .{}) catch continue;
        defer f.close(io);
        var rb: [8192]u8 = undefined;
        var rs = f.reader(io, &rb);
        const len = rs.interface.takeInt(u64, .little) catch continue;
        if (len > 64 << 20) continue;
        const hdr = try a.alloc(u8, @intCast(len));
        rs.interface.readSliceAll(hdr) catch continue;
        const h = std.json.parseFromSliceLeaky(std.json.Value, a, hdr, .{}) catch continue;
        if (h != .object) continue;
        var it = h.object.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            if (std.mem.eql(u8, key, "__metadata__")) continue;
            const foreign = if (weight_map) |wm| blk: {
                const owner = wm.get(key);
                break :blk owner != null and owner.? == .string and !std.mem.eql(u8, owner.?.string, name);
            } else false;
            if (!foreign and weights_load.shouldKeepWeightKey(key, keep_vision)) continue;
            const off = (if (e.value_ptr.* == .object) e.value_ptr.object.get("data_offsets") else null) orelse continue;
            if (off != .array or off.array.items.len != 2 or off.array.items[0] != .integer or off.array.items[1] != .integer) continue;
            skipped += @intCast(@max(off.array.items[1].integer - off.array.items[0].integer, 0));
        }
    }
    return skipped;
}

fn residentBytes(p: *const abi.Parsed, model_dir: abi.Str, _: abi.Str, shards: u64, out: *u64) callconv(.c) Verdict {
    const skipped = skippedWeightBytes(gpa, model_dir.slice(), p.caps.images) catch |e|
        return Verdict.named(.failed, @errorName(e));
    out.* = shards -| skipped;
    return .ok;
}

fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    return trunk.load(ctx) catch |e| {
        out.* = switch (e) {
            error.OutOfMemory => Verdict.refuse(.failed, "nemochonk: out of memory"),
            error.MissingWeight => Verdict.refuse(.failed, "MissingWeight"),
            error.UnsupportedWeightSource => Verdict.refuse(.unsupported, "nemochonk: requires resident weight source"),
            else => Verdict.named(.failed, @errorName(e)),
        };
        return null;
    };
}

fn unload(mp: *anyopaque) callconv(.c) void {
    const m = trunk.of(mp);
    m.deinit();
    gpa.destroy(m);
}

fn clearOut(out: *abi.ForwardOut) void {
    for ([_]*abi.Array{ &out.logits, &out.hidden }) |a| if (a.ctx != null) {
        _ = mlx.mlx_array_free(.{ .ctx = a.ctx });
        a.* = .{};
    };
}

fn hostIds(tokens: []const u32) !Array {
    const buf = try gpa.alloc(i32, tokens.len);
    defer gpa.free(buf);
    for (tokens, buf) |t, *b| b.* = std.math.cast(i32, t) orelse return error.TokenOutOfRange;
    return mlx.mlx_array_new_data(buf.ptr, &[_]c_int{ 1, @intCast(tokens.len) }, 2, .int32);
}

fn tokenIds(f: *const abi.Forward) !Array {
    if (f.ids.ctx != null) {
        var r = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&r, .{ .ctx = f.ids.ctx });
        return r;
    }
    return hostIds(f.tokens.slice());
}

fn finish(m: *const trunk.Model, f: *const abi.Forward, hidden_in: Array, out: *abi.ForwardOut) !void {
    defer _ = mlx.mlx_array_free(hidden_in);
    if (f.want_hidden) {
        var h = mlx.mlx_array_new();
        _ = mlx.mlx_array_set(&h, hidden_in);
        out.hidden = .{ .ctx = h.ctx };
    }
    if (f.logits == .none) return;

    const s = m.s;
    const hsh = mlx.getShape(hidden_in); // [1, S, D]
    var last_h = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(last_h);
    const head_in = if (f.logits == .last_row and hsh[1] > 1) blk: {
        try mlx.check(mlx.mlx_slice(&last_h, hidden_in, &[_]c_int{ 0, hsh[1] - 1, 0 }, 3, &[_]c_int{ 1, hsh[1], hsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        break :blk last_h;
    } else hidden_in;

    const logits = try m.lmHead(head_in);
    defer _ = mlx.mlx_array_free(logits);
    const lsh = mlx.getShape(logits); // [1, R_out, V]
    var rows = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(rows);
    try mlx.check(mlx.mlx_reshape(&rows, logits, &[_]c_int{ lsh[1], lsh[2] }, 2, s));
    out.logits = .{ .ctx = rows.ctx };
}

fn forwardOne(m: *const trunk.Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const ids = try tokenIds(f);
    defer _ = mlx.mlx_array_free(ids);
    const st: fwd.Step = .{
        .slots = .{ .ops = ops, .caches = f.caches.slice(), .positions = f.positions.slice() },
        .capture = f.mode == .verify,
        .eval_every = f.eval_every,
    };
    try finish(m, f, try fwd.hidden(m, &st, ids), out);
}

fn forwardBatched(m: *const trunk.Model, ops: *const abi.CacheOps, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    const s = m.s;
    const n = f.caches.len;
    const groups = (n + fwd.BATCH_MAX - 1) / fwd.BATCH_MAX;
    const l_parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(l_parts);
    const h_parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(h_parts);
    _ = groups;

    var start: usize = 0;
    while (start < n) : (start += fwd.BATCH_MAX) {
        const end = @min(n, start + fwd.BATCH_MAX);
        const ids = try hostIds(f.tokens.slice()[start..end]);
        defer _ = mlx.mlx_array_free(ids);
        const st: fwd.Step = .{
            .slots = .{ .ops = ops, .caches = f.caches.slice()[start..end], .positions = f.positions.slice()[start..end] },
            .batched = true,
        };
        const h = try fwd.hidden(m, &st, ids);
        defer _ = mlx.mlx_array_free(h);
        const hsh = mlx.getShape(h);
        if (f.want_hidden) {
            var h2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(h2);
            try mlx.check(mlx.mlx_reshape(&h2, h, &[_]c_int{ hsh[1], hsh[2] }, 2, s));
            _ = mlx.mlx_vector_array_append_value(h_parts, h2);
        }
        if (f.logits != .none) {
            const lg = try m.lmHead(h);
            defer _ = mlx.mlx_array_free(lg);
            const lsh = mlx.getShape(lg);
            var l2 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(l2);
            try mlx.check(mlx.mlx_reshape(&l2, lg, &[_]c_int{ lsh[1], lsh[2] }, 2, s));
            _ = mlx.mlx_vector_array_append_value(l_parts, l2);
        }
    }

    if (f.logits != .none) {
        var all_l = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(all_l);
        try mlx.check(mlx.mlx_concatenate_axis(&all_l, l_parts, 0, s));
        out.logits = .{ .ctx = all_l.ctx };
    }
    if (f.want_hidden) {
        var all_h = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(all_h);
        try mlx.check(mlx.mlx_concatenate_axis(&all_h, h_parts, 0, s));
        out.hidden = .{ .ctx = all_h.ctx };
    }
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m = trunk.of(mp);
    if (!abi.declaresMode(m.caps, f.mode)) return Verdict.refuse(.unsupported, "nemochonk: forward mode not declared");
    const ops = f.cache_ops orelse return Verdict.refuse(.unsupported, "nemochonk: forward without cache_ops");
    if (f.capture_layers.len > 0 or f.media.ctx != null)
        return Verdict.refuse(.unsupported, "nemochonk: no DFlash captures or media rows");

    if (f.mode == .batched_rows) {
        if (f.rows != 1 or f.tokens.len != f.caches.len or f.positions.len != f.caches.len)
            return Verdict.refuse(.unsupported, "nemochonk: batched_rows expects one token per slot");
        forwardBatched(m, ops, f, out) catch |e| {
            clearOut(out);
            return Verdict.named(.failed, @errorName(e));
        };
        return .ok;
    }

    if (f.caches.len != 1 or f.positions.len != 1)
        return Verdict.refuse(.unsupported, "nemochonk: one slot per forward");
    forwardOne(m, ops, f, out) catch |e| {
        clearOut(out);
        return Verdict.named(.failed, @errorName(e));
    };
    return .ok;
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try fixture.tinyFiles(a, 9507) };
}

// ── tests ──

test "nemochonk plugin: layout and bill match Nano 95B geometry" {
    const testing = std.testing;
    const mem: sdk.fixture.MemDir = .{ .files = &.{} };
    const dir = mem.packDir();
    var p: abi.Parsed = .{};
    try testing.expect(config.parse(&dir, abi.Str.of(fixture.tiny_config), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);

    var lc: [8]abi.LayerCache = undefined;
    const n = layout(&p, null, &lc, lc.len);
    try testing.expectEqual(@as(u32, 4), n);
    try testing.expectEqual(abi.LayerKind.linear, lc[0].kind);
    try testing.expectEqual(abi.LayerKind.linear, lc[1].kind);
    try testing.expectEqual(abi.LayerKind.full, lc[2].kind);
    try testing.expect(lc[2].nope);
    try testing.expectEqual(@as(u32, 1), lc[2].kv_heads);
    try testing.expectEqual(@as(u32, 64), lc[2].k_dim); // head_dim(32) + index_head_dim(32)
    try testing.expectEqual(@as(u32, 32), lc[2].v_dim);
    try testing.expectEqual(abi.LayerKind.linear, lc[3].kind);

    var b: abi.Bill = .{};
    bill(&p, &.{}, &b);
    try testing.expectEqual(@as(u64, (64 + 32) * 2), b.kv_per_token);
    try testing.expect(b.ssm_checkpoint > 0);
}

test "nemochonk plugin: residentBytes excludes skipped vision tower weights" {
    const testing = std.testing;
    const io = std.Io.Threaded.global_single_threaded.io();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Single-shard pack containing text weights and Pixtral vision tower weights.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var ts = sdk.tensors.Tensors.init(a, 101);
        try ts.rand("layers.0.norm.weight", .{}, &.{64}, .BF16, 1.0); // 128 B kept
        try ts.rand("output.weight", .{}, &.{ 32, 64 }, .BF16, 1.0); // 4096 B kept
        try ts.rand("vision_encoder.blocks.0.weight", .{}, &.{ 64, 64 }, .BF16, 1.0); // 8192 B skipped
        try ts.rand("patch_merger.weight", .{}, &.{ 16, 64 }, .BF16, 1.0); // 2048 B skipped
        try ts.rand("pre_mm_projector_norm.weight", .{}, &.{64}, .BF16, 1.0); // 128 B skipped
        try ts.rand("vision_language_adapter.w1.weight", .{}, &.{ 32, 64 }, .BF16, 1.0); // 4096 B skipped
        const bytes = try ts.bytes();
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = bytes });

        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = buf[0..try tmp.dir.realPath(io, &buf)];
        const p: abi.Parsed = .{ .caps = .{ .images = false } };
        var billed: u64 = 0;
        try testing.expect(residentBytes(&p, .of(root), .{}, bytes.len, &billed).isOk());
        const expected_vision: u64 = 8192 + 2048 + 128 + 4096;
        try testing.expectEqual(@as(u64, bytes.len) - expected_vision, billed);

        // With images enabled in caps, the vision weights stay billed.
        const p_vis: abi.Parsed = .{ .caps = .{ .images = true } };
        var billed_vis: u64 = 0;
        try testing.expect(residentBytes(&p_vis, .of(root), .{}, bytes.len, &billed_vis).isOk());
        try testing.expectEqual(@as(u64, bytes.len), billed_vis);
    }

    // Sharded pack with model.safetensors.index.json across two shards.
    {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var t1 = sdk.tensors.Tensors.init(a, 102);
        try t1.rand("layers.0.norm.weight", .{}, &.{128}, .BF16, 1.0); // 256 B kept
        try t1.rand("vision_encoder.conv.weight", .{}, &.{ 64, 128 }, .BF16, 1.0); // 16384 B skipped
        const s1 = try t1.bytes();

        var t2 = sdk.tensors.Tensors.init(a, 103);
        try t2.rand("mtp_norm.weight", .{}, &.{128}, .BF16, 1.0); // 256 B kept
        try t2.rand("vision_language_adapter.w2.weight", .{}, &.{ 32, 128 }, .BF16, 1.0); // 8192 B skipped
        const s2 = try t2.bytes();

        try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00002.safetensors", .data = s1 });
        try tmp.dir.writeFile(io, .{ .sub_path = "model-00002-of-00002.safetensors", .data = s2 });
        const idx_json =
            \\{"weight_map":{
            \\ "layers.0.norm.weight":"model-00001-of-00002.safetensors",
            \\ "vision_encoder.conv.weight":"model-00001-of-00002.safetensors",
            \\ "mtp_norm.weight":"model-00002-of-00002.safetensors",
            \\ "vision_language_adapter.w2.weight":"model-00002-of-00002.safetensors"
            \\}}
        ;
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx_json });

        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const root = buf[0..try tmp.dir.realPath(io, &buf)];
        const total_shards: u64 = s1.len + s2.len;
        const p: abi.Parsed = .{ .caps = .{ .images = false } };
        var billed: u64 = 0;
        try testing.expect(residentBytes(&p, .of(root), .{}, total_shards, &billed).isOk());
        try testing.expectEqual(total_shards - (16384 + 8192), billed);
    }
}

test "nemochonk plugin: passes plugin conformance suite" {
    try @import("../../sdk/testing/conformance.zig").expectPlugin(@This());
}

test "nemochonk plugin: BG4v3 2-tier pack passes plugin conformance suite" {
    const conf = @import("../../sdk/testing/conformance.zig");
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const subject: conf.Subject = .{
        .name = plugin.name,
        .claims = plugin.claims,
        .table = .{ .model = &table },
        .fixture = .{ .files = try fixture.tinyBg4Files(arena.allocator(), 9508) },
    };
    try conf.expectSubject(std.testing.io, arena.allocator(), subject);
}

fn readBinSlice(comptime E: type, io: std.Io, a: std.mem.Allocator, path: []const u8) ![]E {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 * 1024 * 1024));
    defer a.free(bytes);
    const n = bytes.len / @sizeOf(E);
    const out = try a.alloc(E, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. n * @sizeOf(E)]);
    return out;
}

fn argmaxF32(xs: []const f32) usize {
    var best: usize = 0;
    for (xs[1..], 1..) |v, i| if (v > xs[best]) {
        best = i;
    };
    return best;
}

fn verifyDiskFixture(io: std.Io, a: std.mem.Allocator, dir_path: []const u8, gold_sub: []const u8, promote_f32: bool, use_gpu: bool) !void {
    const testing = std.testing;
    const Resident = @import("../../sdk/weights/resident.zig").Resident;
    const loadWeightsOpt = @import("../../sdk/weights/load.zig").loadWeightsOpt;
    const test_cache = @import("../../sdk/testing/cache_ops.zig");

    const cfg_path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir_path});
    defer a.free(cfg_path);
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, a, .limited(4 * 1024 * 1024));
    defer a.free(cfg_bytes);

    var p: abi.Parsed = .{};
    const mem: sdk.fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = cfg_bytes }} };
    const pdir = mem.packDir();
    try testing.expect(config.parse(&pdir, abi.Str.of(cfg_bytes), .{}, null, true, &p).isOk());
    defer config.freeParsed(&p);

    const stream: mlx.mlx_stream = if (use_gpu) mlx.gpuStream() else mlx.mlx_default_cpu_stream_new();
    defer if (!use_gpu) {
        _ = mlx.mlx_stream_free(stream);
    };

    var weights = Resident.adopt(try loadWeightsOpt(io, gpa, dir_path, .{ .vision = false, .audio_tower = false }));
    defer weights.deinit();

    if (promote_f32) {
        var it = weights.weights.map.iterator();
        while (it.next()) |e| {
            if (mlx.mlx_array_dtype(e.value_ptr.*) == .bfloat16) {
                var f = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_astype(&f, e.value_ptr.*, .float32, stream));
                try mlx.check(mlx.mlx_array_eval(f));
                _ = mlx.mlx_array_free(e.value_ptr.*);
                e.value_ptr.* = f;
            }
        }
    }

    const src = weights.source();
    var verdict: Verdict = .ok;
    const lctx: abi.LoadCtx = .{
        .model_dir = abi.Str.of(dir_path),
        .dir = &pdir,
        .parsed = &p,
        .weights = &src,
        .stream = .{ .ctx = stream.ctx },
    };
    const mp = load(&lctx, &verdict) orelse return error.FixtureLoadFailed;
    defer unload(mp);
    const m = trunk.of(mp);
    try testing.expect(head.hooks.load(mp, &lctx).isOk());

    const g_ids_path = try std.fmt.allocPrint(a, "{s}/{s}/input_ids.bin", .{ dir_path, gold_sub });
    defer a.free(g_ids_path);
    const g_sh_path = try std.fmt.allocPrint(a, "{s}/{s}/mtp_shifted_inputs.bin", .{ dir_path, gold_sub });
    defer a.free(g_sh_path);
    const g_lg_path = try std.fmt.allocPrint(a, "{s}/{s}/logits.bin", .{ dir_path, gold_sub });
    defer a.free(g_lg_path);
    const g_mtp_path = try std.fmt.allocPrint(a, "{s}/{s}/mtp_logits.bin", .{ dir_path, gold_sub });
    defer a.free(g_mtp_path);

    const ids_i64 = try readBinSlice(i64, io, a, g_ids_path);
    defer a.free(ids_i64);
    const sh_i64 = try readBinSlice(i64, io, a, g_sh_path);
    defer a.free(sh_i64);
    const want_logits = try readBinSlice(f32, io, a, g_lg_path);
    defer a.free(want_logits);
    const want_mtp = try readBinSlice(f32, io, a, g_mtp_path);
    defer a.free(want_mtp);

    const vocab: usize = m.c.vocab_size;
    var trunk_cache = try test_cache.TestCache.init(a, m.c.num_blocks);
    defer trunk_cache.deinit();
    var mtp_cache = try test_cache.TestCache.init(a, m.c.mtp_n_layers);
    defer mtp_cache.deinit();

    var max_trunk_err: f32 = 0.0;
    var max_mtp_err: f32 = 0.0;
    var trunk_dot: f64 = 0.0;
    var trunk_na: f64 = 0.0;
    var trunk_nb: f64 = 0.0;
    var trunk_top1: usize = 0;
    var mtp_top1: usize = 0;
    const mtp_h = &m.mtp.?;

    for (0..4) |step| {
        const s0: usize = if (step == 0) 0 else 7 + step;
        const s1: usize = if (step == 0) 8 else 8 + step;
        const slen = s1 - s0;
        const toks = try a.alloc(u32, slen);
        defer a.free(toks);
        for (0..slen) |i| toks[i] = @intCast(ids_i64[s0 + i]);

        var caches = [_]abi.Handle{trunk_cache.handle()};
        var pos = [_]u32{@intCast(s0)};
        const f_req: abi.Forward = .{
            .mode = if (slen > 1) .prefill else .decode,
            .rows = @intCast(slen),
            .tokens = .{ .ptr = toks.ptr, .len = toks.len },
            .caches = .{ .ptr = &caches, .len = caches.len },
            .positions = .{ .ptr = &pos, .len = pos.len },
            .cache_ops = &test_cache.ops,
            .logits = .all_rows,
            .want_hidden = true,
        };
        var fout: abi.ForwardOut = .{};
        defer clearOut(&fout);
        try testing.expect(forward(mp, &f_req, &fout).isOk());

        const lg_arr: Array = .{ .ctx = fout.logits.ctx };
        try mlx.check(mlx.mlx_array_eval(lg_arr));
        const lg_ptr = mlx.mlx_array_data_float32(lg_arr).?;
        for (0..slen) |i| {
            const got = lg_ptr[i * vocab ..][0..vocab];
            const exp = want_logits[(s0 + i) * vocab ..][0..vocab];
            for (got, exp) |gv, ev| {
                const d = @abs(gv - ev);
                if (d > max_trunk_err) max_trunk_err = d;
                trunk_dot += @as(f64, gv) * @as(f64, ev);
                trunk_na += @as(f64, gv) * @as(f64, gv);
                trunk_nb += @as(f64, ev) * @as(f64, ev);
            }
            if (argmaxF32(got) == argmaxF32(exp)) trunk_top1 += 1;
        }

        // MTP depth-3 replay matching ref_nemochonk.py::drafts
        const sh_ids = try a.alloc(i32, slen);
        defer a.free(sh_ids);
        for (0..slen) |i| sh_ids[i] = @intCast(sh_i64[s0 + i]);
        const sh_arr = mlx.mlx_array_new_data(sh_ids.ptr, &[_]c_int{ 1, @intCast(slen) }, 2, .int32);
        defer _ = mlx.mlx_array_free(sh_arr);
        var mtp_caches = [_]abi.Handle{mtp_cache.handle()};
        const sl_mtp: fwd.Slots = .{ .ops = &test_cache.ops, .caches = &mtp_caches, .positions = &pos };
        var cur_h = try head.stepRows(m, mtp_h, sl_mtp, sh_arr, .{ .ctx = fout.hidden.ctx });
        defer _ = mlx.mlx_array_free(cur_h);

        // Clone mtp_cache into disposable branch for depths 1..2.
        var branch = try test_cache.TestCache.init(a, m.c.mtp_n_layers);
        defer branch.deinit();
        for (mtp_cache.layers, branch.layers) |src_l, *dst_l| {
            dst_l.rows = src_l.rows;
            if (src_l.k.ctx != null) {
                var kc = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&kc, src_l.k);
                dst_l.k = kc;
            }
            if (src_l.v.ctx != null) {
                var vc = mlx.mlx_array_new();
                _ = mlx.mlx_array_set(&vc, src_l.v);
                dst_l.v = vc;
            }
        }
        var br_caches = [_]abi.Handle{branch.handle()};
        const sl_br: fwd.Slots = .{ .ops = &test_cache.ops, .caches = &br_caches, .positions = &pos };

        for (0..3) |depth| {
            const hsh = mlx.getShape(cur_h);
            var last_h = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(last_h);
            try mlx.check(mlx.mlx_slice(&last_h, cur_h, &[_]c_int{ 0, hsh[1] - 1, 0 }, 3, &[_]c_int{ 1, hsh[1], hsh[2] }, 3, &[_]c_int{ 1, 1, 1 }, 3, stream));
            const dlg = try m.lmHead(last_h);
            defer _ = mlx.mlx_array_free(dlg);
            try mlx.check(mlx.mlx_array_eval(dlg));
            const dp = mlx.mlx_array_data_float32(dlg).?[0..vocab];
            const exp_d = want_mtp[(step * 3 + depth) * vocab ..][0..vocab];
            for (dp, exp_d) |gv, ev| {
                const d = @abs(gv - ev);
                if (d > max_mtp_err) max_mtp_err = d;
            }
            const pred = argmaxF32(dp);
            if (pred == argmaxF32(exp_d)) mtp_top1 += 1;

            if (depth + 1 < 3) {
                const next_id = [_]i32{@intCast(pred)};
                const next_arr = mlx.mlx_array_new_data(&next_id, &[_]c_int{ 1, 1 }, 2, .int32);
                defer _ = mlx.mlx_array_free(next_arr);
                const next_h = try head.stepRows(m, mtp_h, sl_br, next_arr, last_h);
                _ = mlx.mlx_array_free(cur_h);
                cur_h = next_h;
            }
        }
    }

    const trunk_cos = trunk_dot / (@sqrt(trunk_na) * @sqrt(trunk_nb));
    std.debug.print(
        "FIXTURE PARITY {s} ({s} {s}): max_trunk={e:.3} cos={d:.6} max_mtp={e:.3} trunk_top1={d}/11 mtp_top1={d}/12\n",
        .{ dir_path, if (promote_f32) "f32" else "bf16", if (use_gpu) "GPU" else "CPU", max_trunk_err, trunk_cos, max_mtp_err, trunk_top1, mtp_top1 },
    );
    if (promote_f32 and !use_gpu) {
        try testing.expect(max_trunk_err < 1e-4);
        try testing.expect(max_mtp_err < 1e-4);
        try testing.expectEqual(@as(usize, 11), trunk_top1);
        try testing.expectEqual(@as(usize, 12), mtp_top1);
    } else if (promote_f32 and use_gpu) {
        try testing.expect(max_trunk_err < 0.01);
        try testing.expect(max_mtp_err < 0.01);
        try testing.expectEqual(@as(usize, 11), trunk_top1);
        try testing.expectEqual(@as(usize, 12), mtp_top1);
    } else {
        // golden_bf16.npz simulates FP8 activations; native BF16 MLX matches trunk cosine > 0.998.
        try testing.expect(trunk_cos > 0.998);
        try testing.expect(trunk_top1 >= 9);
    }
}

test "nemochonk plugin: optional on-disk golden parity on native and BG4v3 fixtures" {
    const root = "/tmp/nemochonk-bg4-fixtures";
    std.Io.Dir.cwd().access(std.testing.io, root, .{}) catch return error.SkipZigTest;
    const a = std.testing.allocator;
    const cases = [_]struct { dir: []const u8, f32_sub: []const u8, bf16_sub: []const u8 }{
        .{ .dir = root ++ "/fixture_tiny", .f32_sub = "golden_raw", .bf16_sub = "golden_bf16_raw" },
        .{ .dir = root ++ "/fixture_flash_tiny", .f32_sub = "golden_raw", .bf16_sub = "golden_bf16_raw" },
        .{ .dir = root ++ "/tiny_48_uniform", .f32_sub = "bg4_golden_fp32_raw", .bf16_sub = "bg4_golden_bf16_raw" },
        .{ .dir = root ++ "/tiny_64_fast", .f32_sub = "bg4_golden_fp32_raw", .bf16_sub = "bg4_golden_bf16_raw" },
    };
    for (cases) |tc| {
        try verifyDiskFixture(std.testing.io, a, tc.dir, tc.f32_sub, true, false);
        if (!mlx.noGpuBackend() and !mlx.virtualGpu()) {
            try verifyDiskFixture(std.testing.io, a, tc.dir, tc.f32_sub, true, true);
            try verifyDiskFixture(std.testing.io, a, tc.dir, tc.bf16_sub, false, true);
        }
    }
}

test {
    _ = config;
    _ = kernels;
    _ = prefill_kernels;
    _ = bg4_v3;
    _ = trunk;
    _ = fwd;
    _ = head;
    _ = fixture;
}
