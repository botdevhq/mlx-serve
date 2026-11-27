//! GLM-5.3 at its real per-layer shapes on synthetic random weights, a few layers so it fits a 64 GB box (a 512 GB
//! readiness check): hidden 6144, 64 heads, q_lora 2048, kv_lora 512, nope 192 / rope 64 / v 256, the indexer's
//! 32 heads of 128 with top-k 2048, 256 routed experts top-8 of inter 2048 plus one shared, vocab 154,880, the MTP
//! layer. Layer 0 dense, the rest routed; the indexer full on layers 0, 1 and every fourth after (1:3 like the release's
//! routed layers). The routed experts are a 4-bit affine bank (group 64) held whole in the slot rows (every expert
//! resident, as a box that holds the model would run it); the MTP layer's experts are EXL3 records (the lane binds no
//! other kind) and its residents BF16. Reports the prompt pass, the serial decode steps and the MTP rounds, and checks
//! every logit it reads is finite.
//!
//! Opt-in: GLM53_SYNTH_REAL="layers,prompt,steps,mtp_depth[,cache_gib,resident,indexer_affine,fused,snapshot]" (e.g.
//! "4,512,64,3"; mtp_depth 0 skips the lane; cache_gib > 0 sets `prompt_cache_gib`; resident 1 sets `resident_scratch`;
//! indexer_affine 1 quantizes the indexer's projections like the trunk, as mlx-community's 4-bit build does; fused 0
//! keeps the stock decode route (`fused_decode` off), 1 (the default) is the resident fused route, 2 runs the serial
//! decode on both and requires every step's logits equal bit for bit; 3 runs the serial decode twice on the fused route,
//! on its kernels and then on the expert-major ones (`decode_expert_major`), 4 the op chain's router then the fused
//! router (`fused_router`), 5 glm53-fused's route then both, and requires the same). The pack
//! (~5.4 GB a routed layer, ~1.5 GB of residents, ~4.3 GB of MTP experts) goes to the test's tmp dir.
//! proof 1 (with mtp_depth > 0, fused 1 or 5: the served routes, 5 with the fused router and the expert-major kernels in
//! both arms) is the drafted-equals-serial proof: the serial arm's tokens and every step's logits, then the lane's
//! rounds, a third with drafts forced to the serial tokens (all accepted: verify windows of depth + 1 rows), a third
//! forced with one wrong draft (the correction), a third the head's own drafts; every committed token and every verify
//! row up to the correction must be the serial step's token and logits bit for bit (`GLM-MTP proof` line). proof 2 is
//! its control: the same rounds with the verify through MLX's multi-row products (no `row_exact`), the differences
//! counted, not required to be zero. Both run a second request on the first's prefix (restored, its prompt pass, its
//! decode) and require the drafted arm to keep the serial arm's prefix and give its tokens and logits. tiny 1 (11th
//! field, proof only) runs it on the tiny model (glm.tinyConfigJson with the MTP layer declared: a few MB of pack;
//! no fused route, router or vqmv shape there, so every verify projection row by row) where a box lacks the disk.
//! snapshot 1 runs the other test instead: the same records as a stream pack and as a snapshot bank over stacked
//! shards (the bank twice on disk, at most 4 layers), the serial decode on both, every step's logits equal bit for bit.

const std = @import("std");
const testing = std.testing;
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const sdk = @import("sdk");
const mlx = sdk.mlx;
const glm = @import("glm_moe_dsa.zig");
const bank_mod = @import("bank.zig");
const exl3_bank = @import("exl3_bank.zig");
const settings = @import("settings.zig");
const module = @import("module.zig");
const mtp_mod = @import("mtp.zig");

const Opts = struct { layers: u32 = 4, prompt: u32 = 512, steps: u32 = 64, mtp_depth: u32 = 3, cache_gib: u32 = 0, resident: u32 = 0, indexer_affine: u32 = 0, fused: u32 = 1, snapshot: u32 = 0, proof: u32 = 0, tiny: u32 = 0 };

fn parseOpts(text: []const u8) !Opts {
    var o: Opts = .{};
    var it = std.mem.tokenizeScalar(u8, text, ',');
    var vals: [11]u32 = .{ o.layers, o.prompt, o.steps, o.mtp_depth, o.cache_gib, o.resident, o.indexer_affine, o.fused, o.snapshot, o.proof, o.tiny };
    var i: usize = 0;
    while (it.next()) |t| : (i += 1) {
        if (i >= vals.len) return error.BadOpts;
        vals[i] = try std.fmt.parseInt(u32, std.mem.trim(u8, t, " "), 10);
    }
    o = .{ .layers = vals[0], .prompt = vals[1], .steps = vals[2], .mtp_depth = vals[3], .cache_gib = vals[4], .resident = vals[5], .indexer_affine = vals[6], .fused = vals[7], .snapshot = vals[8], .proof = vals[9], .tiny = vals[10] };
    if (o.tiny > 1 or (o.tiny == 1 and (o.proof == 0 or o.prompt > 2048))) return error.BadOpts;
    if (o.proof > 2 or (o.proof >= 1 and (o.mtp_depth == 0 or (o.fused != 1 and o.fused != 5)))) return error.BadOpts;
    if (o.layers < 2 or o.layers > 12 or o.prompt < 16 or o.steps < 1 or o.cache_gib > 16 or o.resident > 1 or o.indexer_affine > 1 or o.fused > 5 or o.snapshot > 1 or (o.snapshot == 1 and o.layers > 4)) return error.BadOpts;
    return o;
}

fn isFull(l: usize) bool {
    return l <= 1 or (l - 1) % 4 == 0;
}

/// GLM-5.3's config.json at `layers` layers (layer 0 dense), 4-bit affine at group 64, the MTP layer declared.
fn configJson(a: std.mem.Allocator, layers: u32) ![]u8 {
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.appendSlice(a, "{\"architectures\":[\"GlmMoeDsaForCausalLM\"],\"model_type\":\"glm_moe_dsa\",\"attention_bias\":false,\"eos_token_id\":[154820,154827,154829],");
    try j.appendSlice(a, "\"first_k_dense_replace\":1,\"hidden_act\":\"silu\",\"hidden_size\":6144,\"index_head_dim\":128,\"index_n_heads\":32,\"index_topk\":2048,");
    try j.appendSlice(a, "\"indexer_rope_interleave\":true,\"intermediate_size\":12288,\"kv_lora_rank\":512,\"max_position_embeddings\":1048576,\"moe_intermediate_size\":2048,\"moe_layer_freq\":1,");
    try j.appendSlice(a, "\"n_group\":1,\"n_routed_experts\":256,\"n_shared_experts\":1,\"norm_topk_prob\":true,\"num_attention_heads\":64,\"num_experts_per_tok\":8,");
    try j.print(a, "\"num_hidden_layers\":{d},\"num_key_value_heads\":64,", .{layers});
    try j.appendSlice(a, "\"q_lora_rank\":2048,\"qk_nope_head_dim\":192,\"qk_rope_head_dim\":64,\"rms_norm_eps\":1e-05,\"rope_interleave\":true,\"rope_parameters\":{\"rope_theta\":8000000,\"rope_type\":\"default\"},");
    try j.appendSlice(a, "\"routed_scaling_factor\":2.5,\"scoring_func\":\"sigmoid\",\"tie_word_embeddings\":false,\"topk_group\":1,\"topk_method\":\"noaux_tc\",\"v_head_dim\":256,\"vocab_size\":154880,");
    try j.appendSlice(a, "\"num_nextn_predict_layers\":1,\"index_share_for_mtp_iteration\":true,\"indexer_types\":[");
    for (0..layers) |l| try j.print(a, "{s}\"{s}\"", .{ if (l == 0) "" else ",", if (isFull(l)) "full" else "shared" });
    try j.appendSlice(a, "],\"mlp_layer_types\":[");
    for (0..layers) |l| try j.print(a, "{s}\"{s}\"", .{ if (l == 0) "" else ",", if (l < 1) "dense" else "sparse" });
    try j.appendSlice(a, "],\"quantization\":{\"group_size\":64,\"bits\":4}}");
    return j.toOwnedSlice(a);
}

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

const affine_templates: u64 = 16;

/// The template record (layer index, expert) holds.
fn tmplOf(l: u64, e: u64) u64 {
    return (l * 7 + e * 5) % affine_templates;
}

/// 16 random 4-bit affine records of `c`'s geometry, a record's bytes apart: codes random, scales small, biases centring
/// the codes. Caller frees.
fn affineTemplates(a: std.mem.Allocator, c: *const glm.Config, seed: u64) ![]u8 {
    const segs = bank_mod.layerSegments(4, c.hidden_size, c.moe_intermediate_size).?;
    const logical = bank_mod.logicalBytes(&segs);
    const rb = bank_mod.recordBytes(logical);
    const tmpl = try a.alloc(u8, @intCast(affine_templates * rb));
    errdefer a.free(tmpl);
    @memset(tmpl, 0);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    const scale: f32 = 0.08 / 15.0;
    for (0..affine_templates) |t| {
        const rec = tmpl[@intCast(t * rb)..][0..@intCast(logical)];
        for (segs, 0..) |sg, k| {
            const bytes = rec[@intCast(sg.offset)..][0..@intCast(sg.length)];
            if (k % 3 == 0) {
                r.bytes(bytes);
                continue;
            }
            for (0..bytes.len / 2) |i| {
                const v: f32 = if (k % 3 == 1) scale * (0.75 + 0.5 * r.float(f32)) else -7.5 * scale * (0.75 + 0.5 * r.float(f32));
                std.mem.writeInt(u16, bytes[2 * i ..][0..2], bf16(v), .little);
            }
        }
    }
    return tmpl;
}

/// A 4-bit affine bank of `c`'s routed layers, records drawn from the templates, written in pieces (one write over
/// 2 GiB fails on macOS); the manifest as `bank.writeSynth`'s.
fn writeAffineBank(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, seed: u64) !u64 {
    const rb = bank_mod.recordBytes(bank_mod.logicalBytes(&bank_mod.layerSegments(4, c.hidden_size, c.moe_intermediate_size).?));
    const tmpl = try affineTemplates(a, c, seed);
    defer a.free(tmpl);
    var f = try dir.createFile(io, "experts.bin", .{});
    defer f.close(io);
    for (0..c.nSparse()) |l| for (0..c.n_routed_experts) |e| try f.writeStreamingAll(io, tmpl[@intCast(tmplOf(l, e) * rb)..][0..@intCast(rb)]);
    return writeAffineManifest(a, io, dir, c, null);
}

/// The same bank as an mlx-lm snapshot's shards in `dir`: a shard per routed layer, a tensor of odd length first (so
/// no expert tensor starts on a block), then the layer's nine stacked tensors. Returns the manifest's `snapshot`
/// object for a pack directory beside `dir` (`rel`: the snapshot's path from it). Caller frees.
fn writeAffineShards(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, seed: u64, rel: []const u8) ![]u8 {
    const segs = bank_mod.layerSegments(4, c.hidden_size, c.moe_intermediate_size).?;
    const rb = bank_mod.recordBytes(bank_mod.logicalBytes(&segs));
    const tmpl = try affineTemplates(a, c, seed);
    defer a.free(tmpl);
    var sparse: [glm.max_layers]u32 = undefined;
    const layers = c.sparseLayers(&sparse);
    const ne: u64 = c.n_routed_experts;
    var shards: std.ArrayList(u8) = .empty;
    defer shards.deinit(a);
    var tensors: std.ArrayList(u8) = .empty;
    defer tensors.deinit(a);
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    for (layers, 0..) |ml, l| {
        const pad: u64 = 1001 + 2 * l;
        var name_buf: [64]u8 = undefined;
        const file = try std.fmt.bufPrint(&name_buf, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ l + 1, layers.len });
        hdr.clearRetainingCapacity();
        try hdr.print(a, "{{\"__metadata__\":{{\"format\":\"mlx\"}},\"model.layers.{d}.pad\":{{\"dtype\":\"U8\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}", .{ ml, pad, pad });
        try tensors.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"tensors\":[", .{ if (l == 0) "" else ",", ml, l });
        var off = pad;
        for (segs, 0..) |sg, k| {
            var nb: [96]u8 = undefined;
            const name = bank_mod.snapshotTensorName(&nb, ml, k);
            const entry = try std.fmt.allocPrint(a, "\"dtype\":\"{s}\",\"shape\":[{d},{d},{d}],\"data_offsets\":[{d},{d}]", .{ @tagName(sg.dtype), ne, sg.shape[0], sg.shape[1], off, off + ne * sg.length });
            defer a.free(entry);
            try hdr.print(a, ",\"{s}\":{{{s}}}", .{ name, entry });
            try tensors.print(a, "{s}{{\"component\":\"{s}\",\"name\":\"{s}\",\"shard\":\"{s}\",{s}}}", .{ if (k == 0) "" else ",", bank_mod.Component.name(@enumFromInt(k)), name, file, entry });
            off += ne * sg.length;
        }
        try hdr.append(a, '}');
        while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');
        try tensors.appendSlice(a, "]}");
        var f = try dir.createFile(io, file, .{});
        defer f.close(io);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, hdr.items.len, .little);
        try f.writeStreamingAll(io, &len);
        try f.writeStreamingAll(io, hdr.items);
        try f.writeStreamingAll(io, tmpl[0..@intCast(pad)]);
        for (segs) |sg| for (0..ne) |e| try f.writeStreamingAll(io, tmpl[@intCast(tmplOf(l, e) * rb + sg.offset)..][0..@intCast(sg.length)]);
        try shards.print(a, "{s}{{\"file\":\"{s}\",\"size\":{d},\"data_start\":{d}}}", .{ if (l == 0) "" else ",", file, 8 + hdr.items.len + off, 8 + hdr.items.len });
    }
    return std.fmt.allocPrint(a, "{{\"dir\":\"{s}\",\"shards\":[{s}],\"layers\":[{s}]}}", .{ rel, shards.items, tensors.items });
}

/// The bank's manifest in `dir`: experts.bin's, or with `snapshot` (its `snapshot` object) a snapshot bank's. Returns
/// the records' bytes.
fn writeAffineManifest(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, snapshot: ?[]const u8) !u64 {
    const segs = bank_mod.layerSegments(4, c.hidden_size, c.moe_intermediate_size).?;
    const logical = bank_mod.logicalBytes(&segs);
    const rb = bank_mod.recordBytes(logical);
    var sparse: [glm.max_layers]u32 = undefined;
    const layers = c.sparseLayers(&sparse);
    const ne: u64 = c.n_routed_experts;
    const total = layers.len * ne * rb;
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(a);
    try j.print(a, "{{\"format\":\"{s}\",\"model_type\":\"glm_moe_dsa\",\"source\":{{\"repo\":\"synthetic\",\"revision\":null}},\"quantization\":{{\"mode\":\"affine\",\"bits\":4,\"group_size\":64}},", .{if (snapshot == null) bank_mod.format else bank_mod.snapshot_format});
    try j.print(a, "\"dims\":{{\"hidden\":{d},\"inter\":{d},\"n_experts\":{d},\"n_layers\":{d}}},\"components\":[", .{ c.hidden_size, c.moe_intermediate_size, ne, layers.len });
    for (0..bank_mod.n_components) |k| try j.print(a, "{s}\"{s}\"", .{ if (k == 0) "" else ",", bank_mod.Component.name(@enumFromInt(k)) });
    try j.appendSlice(a, "],\"layers\":[");
    for (layers, 0..) |ml, l| {
        try j.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"record_bytes\":{d},\"logical_bytes\":{d},\"base_offset\":{d},\"segments\":[", .{ if (l == 0) "" else ",", ml, l, rb, logical, l * ne * rb });
        for (segs, 0..) |sg, k| try j.print(a, "{s}{{\"component\":\"{s}\",\"dtype\":\"{s}\",\"shape\":[{d},{d}],\"offset\":{d},\"length\":{d}}}", .{ if (k == 0) "" else ",", bank_mod.Component.name(@enumFromInt(k)), if (k % 3 == 0) "U32" else "BF16", sg.shape[0], sg.shape[1], sg.offset, sg.length });
        try j.appendSlice(a, "]}");
    }
    if (snapshot) |text| {
        try j.print(a, "],\"sidecar\":{{\"alignment\":4096,\"size\":{d}}},\"snapshot\":{s},\"records\":[", .{ total, text });
    } else try j.print(a, "],\"sidecar\":{{\"file\":\"experts.bin\",\"alignment\":4096,\"size\":{d}}},\"records\":[", .{total});
    const zero_sha: [64]u8 = @splat('0');
    for (layers, 0..) |ml, l| for (0..ne) |e| {
        try j.print(a, "{s}{{\"layer\":{d},\"index\":{d},\"expert\":{d},\"sidecar_offset\":{d},\"record_bytes\":{d},\"logical_bytes\":{d},\"sha256\":\"{s}\"}}", .{ if (l == 0 and e == 0) "" else ",", ml, l, e, (l * ne + e) * rb, rb, logical, &zero_sha });
    };
    try j.print(a, "],\"parity\":{{\"all_pass\":true,\"checked\":{d},\"total\":{d},\"method\":\"bytes-equal-source\"}}}}", .{ layers.len * ne, layers.len * ne });
    try dir.writeFile(io, .{ .sub_path = bank_mod.manifest_file, .data = j.items });
    return total;
}

/// The MTP directory of the affine module (`mtp.BankKind.affine`): the residents file alone, the spec's tensors at random
/// (BF16 floats small, norms near 1, the experts' 4-bit codes random with small scales and biases centring them).
fn writeMtp(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, seed: u64) !u64 {
    try dir.createDirPath(io, mtp_mod.dir_name);
    var sub = try dir.openDir(io, mtp_mod.dir_name, .{});
    defer sub.close(io);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var written: u64 = 0;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const spec = try mtp_mod.residentSpec(arena.allocator(), c, .affine);
    const st = sdk.testing;
    const ts = try arena.allocator().alloc(st.StTensor, spec.len);
    const scale: f32 = 0.08 / 15.0;
    for (spec, ts) |*p, *t| {
        var n: u64 = p.dtypes[0].size();
        for (p.shapeOf()) |d| n *= d;
        const bytes = try arena.allocator().alloc(u8, @intCast(n));
        if (p.dtypes[0] == .U32) {
            r.bytes(bytes);
        } else {
            const f32s = p.dtypes[0] == .F32;
            const width: usize = if (f32s) 4 else 2;
            for (0..bytes.len / width) |i| {
                const v: f32 = if (std.mem.endsWith(u8, p.name, ".scales"))
                    scale * (0.75 + 0.5 * r.float(f32))
                else if (std.mem.endsWith(u8, p.name, ".biases"))
                    -7.5 * scale * (0.75 + 0.5 * r.float(f32))
                else if (std.mem.indexOf(u8, p.name, "norm") != null)
                    0.75 + 0.5 * r.float(f32)
                else
                    (r.float(f32) * 2 - 1) * 0.02;
                if (f32s) std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, bytes[2 * i ..][0..2], bf16(v), .little);
            }
        }
        t.* = .{ .name = p.name, .dtype = @tagName(p.dtypes[0]), .shape = p.shapeOf(), .len = n, .bytes = bytes };
        written += n;
    }
    const file = try st.safetensors(a, ts, .{ .metadata = true, .pad = true });
    defer a.free(file);
    // In pieces: one write over 2 GiB fails on macOS (the experts are ~5.4 GB).
    var f = try sub.createFile(io, mtp_mod.residents_file, .{});
    defer f.close(io);
    var at: usize = 0;
    while (at < file.len) {
        const end = @min(at + (1 << 30), file.len);
        try f.writeStreamingAll(io, file[at..end]);
        at = end;
    }
    return written;
}

/// The trunk's residents (`glm.writeResidents` writes zeros) at random: packed codes random, scales small, biases
/// centring the codes, norms near 1, every other float small (`glm53_exl3/quant.zig`'s randomResidents).
fn randomResidents(a: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, c: *const glm.Config, seed: u64) !u64 {
    const file = try dir.readFileAlloc(io, "model.safetensors", a, .unlimited);
    defer a.free(file);
    const hlen: usize = @intCast(std.mem.readInt(u64, file[0..8], .little));
    const parsed = try std.json.parseFromSlice(std.json.Value, a, file[8..][0..hlen], .{});
    defer parsed.deinit();
    const data = file[8 + hlen ..];
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    var it = parsed.value.object.iterator();
    while (it.next()) |kv| {
        const tname = kv.key_ptr.*;
        if (std.mem.eql(u8, tname, "__metadata__")) continue;
        const o = kv.value_ptr.object;
        const dt = o.get("dtype").?.string;
        const offs = o.get("data_offsets").?.array.items;
        const bytes = data[@intCast(offs[0].integer)..@intCast(offs[1].integer)];
        if (std.mem.eql(u8, dt, "U32")) {
            r.bytes(bytes);
            continue;
        }
        const path = tname[0 .. std.mem.lastIndexOfScalar(u8, tname, '.') orelse tname.len];
        const levels: f32 = @floatFromInt((@as(u32, 1) << @intCast(c.quant.bitsOf(path))) - 1);
        const scale: f32 = 0.08 / levels;
        const f32s = std.mem.eql(u8, dt, "F32");
        const width: usize = if (f32s) 4 else 2;
        for (0..bytes.len / width) |i| {
            const v: f32 = if (std.mem.endsWith(u8, tname, ".scales"))
                scale * (0.75 + 0.5 * r.float(f32))
            else if (std.mem.endsWith(u8, tname, ".biases"))
                -0.5 * levels * scale * (0.75 + 0.5 * r.float(f32))
            else if (std.mem.indexOf(u8, tname, "norm") != null)
                0.75 + 0.5 * r.float(f32)
            else
                (r.float(f32) * 2 - 1) * 0.02;
            if (f32s) std.mem.writeInt(u32, bytes[4 * i ..][0..4], @bitCast(v), .little) else std.mem.writeInt(u16, bytes[2 * i ..][0..2], bf16(v), .little);
        }
    }
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
    return data.len;
}

fn nowNs() u64 {
    return @intCast(std.Io.Timestamp.now(testing.io, .awake).nanoseconds);
}

fn finiteRow(m: anytype, lg: mlx.mlx_array, row: []f32) !bool {
    const mk = m.g.mark();
    defer m.g.resetTo(mk);
    _ = try m.g.hostF32(try m.g.astype(lg, .float32), row);
    for (row) |v| if (!std.math.isFinite(v)) return false;
    return true;
}

fn median(xs: []u64) u64 {
    std.mem.sort(u64, xs, {}, std.sort.asc(u64));
    return xs[xs.len / 2];
}

test "glm53 real shapes: a few GLM-5.3 layers at the release's dims on random weights: prompt, serial decode and MTP rounds, every logit finite" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const spec = env.span(.GLM53_SYNTH_REAL) orelse return error.SkipZigTest;
    const o = try parseOpts(spec);
    if (o.snapshot == 1) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const text = if (o.tiny == 1) blk: {
        const t0_ = try glm.tinyConfigJson(a, glm.tiny_quant);
        defer a.free(t0_);
        break :blk try std.mem.concat(a, u8, &.{ "{\"num_nextn_predict_layers\":1,\"index_share_for_mtp_iteration\":true,", t0_[1..] });
    } else try configJson(a, o.layers);
    defer a.free(text);
    var diag: glm.Diag = .{};
    var model = glm.Config.parse(a, text, null, &diag) catch |e| {
        std.debug.print("refused: {s}\n", .{diag.message()});
        return e;
    };
    // The pack's indexer as the option says (the spec writes it so; the module reads it off the loaded weights).
    model.indexer_affine = o.indexer_affine == 1;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    var t0 = nowNs();
    const bank_bytes = try writeAffineBank(a, io, tmp.dir, &model, 0x6153);
    try glm.writeResidents(a, io, tmp.dir, &model);
    const res_bytes = try randomResidents(a, io, tmp.dir, &model, 0x5ee);
    const mtp_bytes = if (o.mtp_depth > 0) try writeMtp(a, io, tmp.dir, &model, 0x77) else 0;
    std.debug.print("GLM53-SYNTH pack: {d} layers ({d} routed), bank {d:.2} GB, residents {d:.3} GB, MTP {d:.3} GB, written in {d:.1} s\n", .{ o.layers, model.nSparse(), @as(f64, @floatFromInt(bank_bytes)) / 1e9, @as(f64, @floatFromInt(res_bytes)) / 1e9, @as(f64, @floatFromInt(mtp_bytes)) / 1e9, @as(f64, @floatFromInt(nowNs() - t0)) / 1e9 });
    var rbuf: [512]u8 = undefined;
    const dir = try bank_mod.tmpRoot(&tmp, &rbuf);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const row = try a.alloc(f32, model.vocab_size);
    defer a.free(row);
    var prng = std.Random.DefaultPrng.init(0x9e3);
    const prompt = try a.alloc(u32, o.prompt);
    defer a.free(prompt);
    for (prompt) |*t| t.* = prng.random().uintLessThan(u32, @min(150000, model.vocab_size));
    const ctx: u32 = o.prompt + o.steps * (o.mtp_depth + 1) + 512;
    var nonfinite: u32 = 0;

    // The serial decode (no lane): once, or on the stock route and then on the resident fused one (fused 2), every
    // step's logits digested. Then the MTP lane (mtp_depth > 0).
    const n_serial: u32 = if (o.fused >= 2 and o.proof == 0) 2 else 1;
    // proof 1: the serial arm's tokens after the prompt's (`gen[0]` the prompt's argmax, `gen[i + 1]` step i's).
    var gen: std.ArrayList(u32) = .empty;
    defer gen.deinit(a);
    var proof_rows: u64 = 0;
    var proof_tokens: u64 = 0;
    var proof_differ: u64 = 0;
    var proof_rounds: [3]u64 = @splat(0);
    // proof: a second request on the first's prefix (the prompt and 24 generated tokens, then 12 new ones): each arm's
    // kept prefix, and the serial arm's tokens and logits digests after it.
    var gen2: std.ArrayList(u32) = .empty;
    defer gen2.deinit(a);
    var dig2: std.ArrayList(u64) = .empty;
    defer dig2.deinit(a);
    var kept2: [2]u64 = .{ 0, 0 };
    var proof2_rows: u64 = 0;
    const arms: u32 = n_serial + @intFromBool(o.mtp_depth > 0);
    var digests: [2]std.ArrayList(u64) = .{ .empty, .empty };
    defer for (&digests) |*d| d.deinit(a);
    var medians: [2]u64 = .{ 0, 0 };
    for (0..arms) |pass| {
        const arm: u32 = if (pass < n_serial) 0 else 1;
        const fused_on = if (o.fused == 2 and arm == 0) pass == 1 else o.fused != 0;
        // fused 3 / 4 / 5: the second serial pass on the expert-major kernels / the fused router / both (the first and
        // the lane as glm53-fused serves them).
        const second = arm == 0 and pass == 1;
        const routed_fused = if (o.proof >= 1) o.fused == 5 else (o.fused == 4 or o.fused == 5) and second;
        const expmaj = if (o.proof >= 1) o.fused == 5 else (o.fused == 3 or o.fused == 5) and second;
        var cfg: settings.Config = .{ .model_dir = dir, .model = try glm.Config.parse(a, text, null, null), .max_context_tokens = ctx, .max_output_tokens = o.steps * (o.mtp_depth + 1) + 256, .expert_rows = model.n_routed_experts, .expert_prefill_rows = model.n_routed_experts, .mtp_depth = if (arm == 1) o.mtp_depth else null, .prompt_cache_bytes = if (o.cache_gib > 0) @as(u64, o.cache_gib) << 30 else null, .resident_scratch = if (o.resident == 1) true else null, .fused_decode = fused_on, .fused_router = if (routed_fused) true else null, .decode_expert_major = if (expmaj) true else null };
        defer cfg.deinit(a);
        var weights = try sdk.loader.dir(io, a, dir, .{});
        defer weights.deinit();
        t0 = nowNs();
        const m = try module.Module.init(a, io, &cfg, &weights, s, .{ .ceiling = 52 << 30, .wired_margin = 0 });
        defer m.deinit();
        const t_load = nowNs() - t0;
        // The settings reached the module: the indexer's form, the short scratch (one row) and the cache limit it bills.
        try testing.expectEqual(o.indexer_affine == 1, m.model.indexer_affine);
        try testing.expectEqual(o.resident == 1, m.inputs.resident_scratch);
        if (o.tiny == 0) try testing.expectEqual(@as(u32, if (o.resident == 1) 1 else 5 * 48), m.stream.transient.rows);
        // The fused router reached the routes on fused 4's second pass only.
        if (o.tiny == 0) try testing.expectEqual(routed_fused, m.routes.router != null);
        if (o.cache_gib > 0) try testing.expect(m.inputs.prompt_cache <= @as(u64, o.cache_gib) << 30);
        std.debug.print("GLM53-SYNTH settings: indexer {s}, scratch {d} rows ({d:.3} GB), prompt cache limit {d:.2} GiB\n", .{ if (m.model.indexer_affine) "affine" else "as stored", m.stream.transient.rows, @as(f64, @floatFromInt(m.stream.promptTransientBytes())) / 1e9, @as(f64, @floatFromInt(m.inputs.prompt_cache)) / (1 << 30) });
        t0 = nowNs();
        const lg0 = try m.prefillAt(0, prompt);
        const t_prompt = nowNs() - t0;
        if (!try finiteRow(m, lg0, row)) nonfinite += 1;
        var t = try m.g.hostArgmax(lg0);
        _ = mlx.mlx_array_free(lg0);
        if (o.proof >= 1 and arm == 0) try gen.append(a, t);
        if (o.proof >= 1 and arm == 1) try testing.expectEqual(gen.items[0], t);
        try m.decodeHandover(.{ .prompt_tokens = o.prompt, .reserved_tokens = o.prompt + o.steps * (o.mtp_depth + 1) + 16, .native_draft = arm == 1 });
        // The fused route serves every routed layer of a pack held whole, and none when the model turns it off.
        if (o.tiny == 0) try testing.expectEqual(@as(u32, if (fused_on) model.nSparse() else 0), m.ex.residentLayers());
        try testing.expectEqual(expmaj, m.ex.opt.expert_major);
        std.debug.print("GLM53-SYNTH arm {s}, decode route {s}: load {d:.1} s, prompt {d} tokens in {d:.2} s ({d:.0} tok/s)\n", .{ if (arm == 0) "serial" else "mtp", if (fused_on) "resident fused" else "stock", @as(f64, @floatFromInt(t_load)) / 1e9, o.prompt, @as(f64, @floatFromInt(t_prompt)) / 1e9, @as(f64, @floatFromInt(o.prompt)) * 1e9 / @as(f64, @floatFromInt(t_prompt)) });
        const times = try a.alloc(u64, o.steps);
        defer a.free(times);
        if (arm == 0) {
            // Warm-up steps first (every expert is already in its slot; this settles MLX's caches), then the timed ones.
            for (0..8) |_| {
                const lg = try m.extend(&.{t});
                t = try m.g.hostArgmax(lg);
                _ = try finiteRow(m, lg, row);
                try digests[pass].append(a, std.hash.Wyhash.hash(t, std.mem.sliceAsBytes(row)));
                if (o.proof >= 1) try gen.append(a, t);
                _ = mlx.mlx_array_free(lg);
            }
            const st0 = m.stats();
            m.ex.host = .{};
            var distinct = std.AutoHashMap(u32, void).init(a);
            defer distinct.deinit();
            for (times, 0..) |*x, i| {
                const s0 = nowNs();
                const lg = try m.extend(&.{t});
                t = try m.g.hostArgmax(lg);
                x.* = nowNs() - s0;
                if (!try finiteRow(m, lg, row) and i % 8 == 0) nonfinite += 1;
                try digests[pass].append(a, std.hash.Wyhash.hash(t, std.mem.sliceAsBytes(row)));
                if (o.proof >= 1) try gen.append(a, t);
                _ = mlx.mlx_array_free(lg);
                try distinct.put(t, {});
            }
            const hs = m.ex.host;
            const st1 = m.stats();
            var sum: u64 = 0;
            for (times) |x| sum += x;
            const mean = sum / times.len;
            medians[pass] = median(times);
            std.debug.print("GLM53-SYNTH serial decode ({s} route): {d} steps at {d}+ positions, median {d:.2} ms, mean {d:.2} ms, min {d:.2} ms a step; expert misses in the timed steps {d} (hits {d}); {d} distinct tokens\n", .{ if (fused_on) "resident fused" else "stock", o.steps, o.prompt, @as(f64, @floatFromInt(medians[pass])) / 1e6, @as(f64, @floatFromInt(mean)) / 1e6, @as(f64, @floatFromInt(std.mem.min(u64, times))) / 1e6, st1.expert_cache_misses - st0.expert_cache_misses, st1.expert_cache_hits - st0.expert_cache_hits, distinct.count() });
            std.debug.print("GLM53-SYNTH host split per step ({s} route): {d} barrier calls, barrier waits {d:.2} ms, routes {d:.2} ms, wave encode {d:.2} ms; {d} fused calls\n", .{ if (fused_on) "resident fused" else "stock", hs.calls / o.steps, @as(f64, @floatFromInt(hs.barrier_ns / o.steps)) / 1e6, @as(f64, @floatFromInt(hs.route_ns / o.steps)) / 1e6, @as(f64, @floatFromInt(hs.wave_ns / o.steps)) / 1e6, hs.fused / o.steps });
        } else if (o.proof >= 1) {
            if (o.proof == 2) m.routes.row_exact = null;
            // Rounds from gen[g] (committed: gen[0 .. g]); verify row r's logits are serial step g + r's.
            const vocab: usize = model.vocab_size;
            const vl = try a.alloc(f32, (o.mtp_depth + 1) * vocab);
            defer a.free(vl);
            var g: usize = 0;
            var rnd: usize = 0;
            var forced: [mtp_mod.max_depth]u32 = undefined;
            while (g + o.mtp_depth + 1 < gen.items.len) : (rnd += 1) {
                const kind = rnd % 3;
                const d: usize = o.mtp_depth;
                @memcpy(forced[0..d], gen.items[g + 1 ..][0..d]);
                // One wrong draft at position rnd % d: the target's correction is the serial token there.
                if (kind == 1) forced[rnd % d] = (forced[rnd % d] + 1) % @as(u32, @intCast(model.vocab_size));
                var probe: module.Module.Probe = .{ .force = if (kind == 2) &.{} else forced[0..d], .verify_logits = vl };
                var r = try m.roundWith(a, gen.items[g], o.mtp_depth, .{ .temperature = 0 }, &probe);
                defer r.deinit(a);
                proof_rounds[kind] += 1;
                // The committed tokens and the next: the serial run's.
                for (r.tokens, 0..) |tk, i| {
                    proof_tokens += 1;
                    if (tk != gen.items[g + i]) proof_differ += 1;
                }
                if (r.next_token != gen.items[g + r.tokens.len]) proof_differ += 1;
                // Each verify row the decision read (the accepted ones and the correction or bonus): serial step g + i.
                for (0..r.accepted + 1) |i| {
                    const lrow = vl[i * vocab ..][0..vocab];
                    const want_tok = gen.items[g + i + 1];
                    proof_rows += 1;
                    if (std.hash.Wyhash.hash(want_tok, std.mem.sliceAsBytes(lrow)) != digests[0].items[g + i]) proof_differ += 1;
                }
                g += r.tokens.len;
            }
            const ds = m.draftStats();
            std.debug.print("GLM-MTP proof{s} depth {d}: {d} rounds (forced right {d}, forced one wrong {d}, own drafts {d}), {d} tokens and {d} verify rows (logits) against the serial run's: {d} differ; drafted {d}, accepted {d}; verify row-exact launches {d}, row-by-row {d}\n", .{ if (o.proof == 2) " (control: verify on MLX's multi-row products)" else "", o.mtp_depth, rnd, proof_rounds[0], proof_rounds[1], proof_rounds[2], proof_tokens, proof_rows, proof_differ, ds.drafted, ds.accepted, @import("rowexact.zig").launched, @import("rowexact.zig").rowwise });
            if (o.proof == 1) try testing.expectEqual(@as(u64, 0), proof_differ);
            try testing.expect(proof_rows > o.steps);
        } else {
            var tokens: u64 = 0;
            for (times) |*x| {
                const s0 = nowNs();
                var r = try m.mtpRound(a, t, o.mtp_depth, .{ .temperature = 0 });
                x.* = nowNs() - s0;
                tokens += r.tokens.len;
                t = r.next_token;
                r.deinit(a);
            }
            const ds = m.draftStats();
            var sum: u64 = 0;
            for (times) |x| sum += x;
            std.debug.print("GLM53-SYNTH mtp depth {d}: {d} rounds, drafted {d}, accepted {d}, generated {d} ({d:.2} a round), round median {d:.2} ms, {d:.1} tok/s over the rounds\n", .{ o.mtp_depth, ds.rounds, ds.drafted, ds.accepted, ds.generated, @as(f64, @floatFromInt(tokens)) / @as(f64, @floatFromInt(o.steps)), @as(f64, @floatFromInt(median(times))) / 1e6, @as(f64, @floatFromInt(tokens)) * 1e9 / @as(f64, @floatFromInt(sum)) });
            // One more serial step after the rounds: the logits finite.
            const lg = try m.extend(&.{t});
            if (!try finiteRow(m, lg, row)) nonfinite += 1;
            _ = mlx.mlx_array_free(lg);
        }
        // Every expert resident: no route ever took a transient row, at the prompt or in decode.
        if (o.resident == 1) try testing.expectEqual(@as(u64, 0), m.stats().transient_loads);
        m.requestEnd();
        if (o.proof >= 1) {
            var p2: std.ArrayList(u32) = .empty;
            defer p2.deinit(a);
            try p2.appendSlice(a, prompt);
            try p2.appendSlice(a, gen.items[0..24]);
            for (0..12) |j| try p2.append(a, @intCast((7919 * (j + 3)) % @min(150000, model.vocab_size)));
            const n2 = m.restorePrefix(p2.items);
            kept2[arm] = n2;
            const lgp = try m.prefillAt(n2, p2.items[n2..]);
            var t2 = try m.g.hostArgmax(lgp);
            _ = try finiteRow(m, lgp, row);
            const d0 = std.hash.Wyhash.hash(t2, std.mem.sliceAsBytes(row));
            _ = mlx.mlx_array_free(lgp);
            try m.decodeHandover(.{ .prompt_tokens = @intCast(p2.items.len), .reserved_tokens = @as(u64, p2.items.len) + 64 * (o.mtp_depth + 1) + 16, .native_draft = arm == 1 });
            if (arm == 0) {
                try gen2.append(a, t2);
                try dig2.append(a, d0);
                for (0..40) |_| {
                    const lg = try m.extend(&.{t2});
                    t2 = try m.g.hostArgmax(lg);
                    _ = try finiteRow(m, lg, row);
                    try dig2.append(a, std.hash.Wyhash.hash(t2, std.mem.sliceAsBytes(row)));
                    try gen2.append(a, t2);
                    _ = mlx.mlx_array_free(lg);
                }
            } else {
                // The prompt's logits, then rounds (forced right, one wrong, own drafts) against the serial request.
                if (d0 != dig2.items[0]) proof_differ += 1;
                const vocab: usize = model.vocab_size;
                const vl = try a.alloc(f32, (o.mtp_depth + 1) * vocab);
                defer a.free(vl);
                var g: usize = 0;
                var rnd: usize = 0;
                var forced: [mtp_mod.max_depth]u32 = undefined;
                while (g + o.mtp_depth + 1 < gen2.items.len) : (rnd += 1) {
                    const d: usize = o.mtp_depth;
                    @memcpy(forced[0..d], gen2.items[g + 1 ..][0..d]);
                    if (rnd % 3 == 1) forced[rnd % d] = (forced[rnd % d] + 1) % @as(u32, @intCast(model.vocab_size));
                    var probe: module.Module.Probe = .{ .force = if (rnd % 3 == 2) &.{} else forced[0..d], .verify_logits = vl };
                    var r = try m.roundWith(a, gen2.items[g], o.mtp_depth, .{ .temperature = 0 }, &probe);
                    defer r.deinit(a);
                    for (r.tokens, 0..) |tk, i| if (tk != gen2.items[g + i]) {
                        proof_differ += 1;
                    };
                    if (r.next_token != gen2.items[g + r.tokens.len]) proof_differ += 1;
                    for (0..r.accepted + 1) |i| {
                        proof2_rows += 1;
                        if (std.hash.Wyhash.hash(gen2.items[g + i + 1], std.mem.sliceAsBytes(vl[i * vocab ..][0..vocab])) != dig2.items[g + i + 1]) proof_differ += 1;
                    }
                    g += r.tokens.len;
                }
                std.debug.print("GLM-MTP proof second request: kept prefix {d} serial / {d} drafted (of {d} prompt tokens), {d} verify rows and the prompt's logits against the serial request's; differ so far {d}; rounds drafted {d}\n", .{ kept2[0], kept2[1], p2.items.len, proof2_rows, proof_differ, m.draftStats().drafted });
                if (o.proof == 1) {
                    try testing.expectEqual(kept2[0], kept2[1]);
                    try testing.expectEqual(@as(u64, 0), proof_differ);
                    try testing.expect(m.draftStats().drafted > 0 and proof2_rows > 30);
                }
            }
            m.requestEnd();
        }
    }
    if (o.fused >= 2 and o.proof == 0) {
        // Every warm-up and timed step: the same token and the same logits, bit for bit.
        var differ: usize = 0;
        for (digests[0].items, digests[1].items) |x, y| differ += @intFromBool(x != y);
        if (o.fused == 4 or o.fused == 5) std.debug.print("GLM53-SYNTH fused router: {d} rows on the fused router, {d} declined ({s})\n", .{ @import("router.zig").engaged, @import("router.zig").declined, @import("router.zig").why[0..@import("router.zig").why_len] });
        const label: []const u8 = switch (o.fused) {
            3 => "expert-major vs fused",
            4 => "fused router vs op chain",
            5 => "fused router + expert-major vs fused",
            else => "fused vs stock",
        };
        std.debug.print("GLM53-SYNTH {s}: {d} steps compared, {d} differ (token and all {d} logits of each); median step {d:.2} -> {d:.2} ms\n", .{ label, digests[0].items.len, differ, model.vocab_size, @as(f64, @floatFromInt(medians[0])) / 1e6, @as(f64, @floatFromInt(medians[1])) / 1e6 });
        try testing.expectEqual(digests[0].items.len, digests[1].items.len);
        if (o.fused == 4 or o.fused == 5) try testing.expect(@import("router.zig").engaged > 0 and @import("router.zig").declined == 0);
        try testing.expectEqual(@as(usize, 0), differ);
    }
    model.deinit(a);
    std.debug.print("GLM53-SYNTH non-finite logit rows: {d}\n", .{nonfinite});
    try testing.expectEqual(@as(u32, 0), nonfinite);
}

test "glm53 mtp pack: the load preflight (the SDK's bill) of an affine pack whose config strips the MTP layer, with mtp_depth and mtp_pack: the affine layer and the release's config.json beside it; without mtp_pack refused by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const text = try glm.tinyConfigJson(a, glm.tiny_quant);
    defer a.free(text);
    var model = try glm.Config.parse(a, text, null, null);
    try testing.expectEqual(@as(u32, 0), model.n_nextn);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    a.free(try bank_mod.writeSynth(a, io, tmp.dir, &model, .{}));
    try glm.writeResidents(a, io, tmp.dir, &model);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = text });
    try tmp.dir.createDirPath(io, "m");
    var mdir = try tmp.dir.openDir(io, "m", .{});
    defer mdir.close(io);
    _ = try writeMtp(a, io, mdir, &model, 0x31);
    const release = try std.mem.concat(a, u8, &.{ "{\"num_nextn_predict_layers\":1,\"index_share_for_mtp_iteration\":true,", text[1..] });
    defer a.free(release);
    try mdir.writeFile(io, .{ .sub_path = mtp_mod.dir_name ++ "/" ++ mtp_mod.release_config_file, .data = release });
    var rbuf: [512]u8 = undefined;
    const dir = try bank_mod.tmpRoot(&tmp, &rbuf);
    var cfg: settings.Config = .{ .model_dir = dir, .model = model, .max_context_tokens = 64, .mtp_depth = 2 };
    defer cfg.deinit(a);
    var diag: glm.Diag = .{};
    // No mtp_pack: the pack's own directory has no MTP layer and its config none: refused by name.
    // The arch calls the bill with an arena (its allocations live until the arena goes).
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const aa = arena.allocator();
    try testing.expectError(error.MtpConfig, bill.loadRequirementBytes(aa, io, &cfg, &diag));
    const mp = try std.fmt.bufPrint(&cfg.mtp_pack_buf, "{s}/m", .{dir});
    cfg.mtp_pack_len = @intCast(mp.len);
    const need = bill.loadRequirementBytes(aa, io, &cfg, &diag) catch |e| {
        std.debug.print("refused: {s}\n", .{diag.message()});
        return e;
    };
    var plain = cfg;
    plain.mtp_depth = null;
    plain.mtp_pack_len = 0;
    const need0 = try bill.loadRequirementBytes(aa, io, &plain, &diag);
    // The lane's residents (its affine experts among them) are in the requirement.
    try testing.expect(need > need0);
}

test "glm53 mtp pack: GLM53_MTP_PREFLIGHT, a real pack's load preflight as the arch runs it (config.json parsed against the release, the model settings applied, the retired / context / output / units checks, the bill with the draft lane's MTP layer), host only" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const spec = env.span(.GLM53_MTP_PREFLIGHT) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const bar = std.mem.indexOfScalar(u8, spec, '|') orelse return error.BadOpts;
    const dir = spec[0..bar];
    const path = try std.fmt.allocPrint(a, "{s}/config.json", .{dir});
    defer a.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(16 << 20));
    defer a.free(text);
    var diag: glm.Diag = .{};
    const model = glm.Config.parse(a, text, &glm.glm53, &diag) catch |e| {
        std.debug.print("GLM-MTP-PREFLIGHT REFUSED: {s}: {s}\n", .{ @errorName(e), diag.message() });
        return e;
    };
    var cfg: settings.Config = .{ .model_dir = dir, .model = model };
    defer cfg.deinit(a);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, spec[bar + 1 ..], .{});
    defer parsed.deinit();
    cfg.applySettings(parsed.value);
    try cfg.checkRetired();
    try cfg.checkCtxSize();
    try cfg.checkMaxOutput();
    try cfg.checkUnitsCap();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const need = bill.loadRequirementBytes(arena.allocator(), io, &cfg, &diag) catch |e| {
        std.debug.print("GLM-MTP-PREFLIGHT REFUSED: {s}: {s}\n", .{ @errorName(e), diag.message() });
        return e;
    };
    std.debug.print("GLM-MTP-PREFLIGHT OK: mtp_depth {d}, mtp_pack {s}: the load requirement {d:.2} GiB\n", .{ cfg.mtpDepth(), cfg.mtpPackDir() orelse "-", @as(f64, @floatFromInt(need)) / (1 << 30) });
}

test "glm53 real shapes: the same few layers as a stream pack and as a snapshot bank over stacked shards: the load's reads of each, and the prompt's and every decode step's token and logits equal bit for bit (GLM53_SYNTH_REAL snapshot 1)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const o = try parseOpts(env.span(.GLM53_SYNTH_REAL) orelse return error.SkipZigTest);
    if (o.snapshot != 1) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const text = try configJson(a, o.layers);
    defer a.free(text);
    var model = try glm.Config.parse(a, text, null, null);
    defer model.deinit(a);
    model.indexer_affine = o.indexer_affine == 1;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [512]u8 = undefined;
    const root = try bank_mod.tmpRoot(&tmp, &rbuf);
    inline for (.{ "stream", "pack", "snap" }) |d| try tmp.dir.createDir(io, d, .default_dir);
    var bank_bytes: u64 = 0;
    {
        var snap = try tmp.dir.openDir(io, "snap", .{});
        defer snap.close(io);
        const snap_text = try writeAffineShards(a, io, snap, &model, 0x6153, "../snap");
        defer a.free(snap_text);
        inline for (.{ "stream", "pack" }, 0..) |d, i| {
            var dir = try tmp.dir.openDir(io, d, .{});
            defer dir.close(io);
            bank_bytes = if (i == 0) try writeAffineBank(a, io, dir, &model, 0x6153) else try writeAffineManifest(a, io, dir, &model, snap_text);
            try glm.writeResidents(a, io, dir, &model);
            _ = try randomResidents(a, io, dir, &model, 0x5ee);
        }
    }
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const row = try a.alloc(f32, model.vocab_size);
    defer a.free(row);
    var prng = std.Random.DefaultPrng.init(0x9e3);
    const prompt = try a.alloc(u32, o.prompt);
    defer a.free(prompt);
    for (prompt) |*t| t.* = prng.random().uintLessThan(u32, 150000);
    var digests: [2]std.ArrayList(u64) = .{ .empty, .empty };
    defer for (&digests) |*d| d.deinit(a);
    var nonfinite: u32 = 0;
    inline for (.{ "stream", "pack" }, 0..) |d, i| {
        var dbuf: [600]u8 = undefined;
        const dir = try std.fmt.bufPrint(&dbuf, "{s}/" ++ d, .{root});
        var cfg: settings.Config = .{ .model_dir = dir, .model = try glm.Config.parse(a, text, null, null), .max_context_tokens = o.prompt + o.steps + 512, .max_output_tokens = o.steps + 256, .expert_rows = model.n_routed_experts, .expert_prefill_rows = model.n_routed_experts, .prompt_cache_bytes = if (o.cache_gib > 0) @as(u64, o.cache_gib) << 30 else null, .resident_scratch = if (o.resident == 1) true else null, .fused_decode = o.fused != 0 };
        defer cfg.deinit(a);
        var weights = try sdk.loader.dir(io, a, dir, .{});
        defer weights.deinit();
        const t0 = nowNs();
        const m = try module.Module.init(a, io, &cfg, &weights, s, .{ .ceiling = 52 << 30, .wired_margin = 0 });
        defer m.deinit();
        const t_load = nowNs() - t0;
        try testing.expectEqual(i == 1, m.bank.extents != null);
        // The preload is every record of the bank, read once.
        const st = m.stats();
        try testing.expectEqual(bank_bytes, st.expert_bytes_read);
        std.debug.print("GLM53-SYNTH {s}: load {d:.1} s; the preload read {d:.2} GB of records in {d} reads, {d:.2} s with a read in flight ({d:.2} GB/s)\n", .{ if (i == 0) "stream pack (experts.bin)" else "snapshot bank (stacked shards)", @as(f64, @floatFromInt(t_load)) / 1e9, @as(f64, @floatFromInt(st.expert_bytes_read)) / 1e9, st.preadv_calls, @as(f64, @floatFromInt(st.read_wall_ns)) / 1e9, @as(f64, @floatFromInt(st.expert_bytes_read)) / @as(f64, @floatFromInt(@max(st.read_wall_ns, 1))) });
        var lg = try m.prefillAt(0, prompt);
        for (0..o.steps + 1) |step| {
            if (!try finiteRow(m, lg, row)) nonfinite += 1;
            const t = try m.g.hostArgmax(lg);
            _ = mlx.mlx_array_free(lg);
            try digests[i].append(a, std.hash.Wyhash.hash(t, std.mem.sliceAsBytes(row)));
            if (step == 0) try m.decodeHandover(.{ .prompt_tokens = o.prompt, .reserved_tokens = o.prompt + o.steps + 16, .native_draft = false });
            if (step == o.steps) break;
            lg = try m.extend(&.{t});
        }
        try testing.expectEqual(bank_bytes, m.stats().expert_bytes_read);
        m.requestEnd();
    }
    var differ: usize = 0;
    for (digests[0].items, digests[1].items) |x, y| differ += @intFromBool(x != y);
    std.debug.print("GLM53-SYNTH snapshot bank vs stream pack: the prompt and {d} decode steps compared, {d} differ (token and all {d} logits of each); non-finite rows {d}\n", .{ o.steps, differ, model.vocab_size, nonfinite });
    try testing.expectEqual(@as(usize, o.steps + 1), digests[1].items.len);
    try testing.expectEqual(@as(usize, 0), differ);
    try testing.expectEqual(@as(u32, 0), nonfinite);
}

test "glm snapshot bank: the module on a snapshot bank gives the stream pack's bits end to end, the prompt's logits and eight decode steps': streaming (misses, the lookahead, event gates) and with every expert resident" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    var synth = bank_mod.snapshot_synth;
    synth.finite = true;
    var sp = try bank_mod.SynthPair.init(synth, .{});
    defer sp.deinit();
    // The same random residents beside both banks.
    inline for (.{ "stream", "pack" }) |d| {
        var dir = try sp.tmp.dir.openDir(io, d, .{});
        defer dir.close(io);
        try glm.writeResidents(a, io, dir, &sp.config);
        _ = try randomResidents(a, io, dir, &sp.config, 0x5ee);
    }
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    const prompt = [_]u32{ 3, 17, 9, 101, 44, 250, 7, 63, 12, 5, 99, 31 };
    const steps = 8;
    // 5 decode rows of 16 experts (3 in the prompt), then all 16 in a prompt row.
    for ([_][2]u32{ .{ 5, 3 }, .{ 16, 16 } }) |rows| {
        var logits: [2][steps + 1][256]f32 = undefined;
        var toks: [2][steps + 1]u32 = undefined;
        var st: [2]sdk_ext.expert.Stats = undefined;
        for ([_]bank_mod.SynthPair.Which{ .stream, .pack }, 0..) |which, i| {
            var dbuf: [600]u8 = undefined;
            const dir = sp.dirOf(which, &dbuf);
            var cfg: settings.Config = .{ .model_dir = dir, .model = try bank_mod.tinyConfig(a), .max_context_tokens = 64, .expert_rows = rows[0], .expert_prefill_rows = rows[1], .expert_lookahead_budget = 3 };
            defer cfg.deinit(a);
            var weights = try sdk.loader.dir(io, a, dir, .{});
            defer weights.deinit();
            const m = try module.Module.init(a, io, &cfg, &weights, s, .{ .ceiling = 64 << 30, .wired_margin = 0 });
            defer m.deinit();
            try testing.expectEqual(which == .pack, m.bank.extents != null);
            for (0..steps + 1) |step| {
                const lg = if (step == 0) try m.prefillAt(0, &prompt) else try m.extend(&.{toks[i][step - 1]});
                defer _ = mlx.mlx_array_free(lg);
                _ = try m.g.hostF32(try m.g.astype(lg, .float32), &logits[i][step]);
                toks[i][step] = try m.g.hostArgmax(lg);
                if (step == 0) try m.decodeHandover(.{ .prompt_tokens = prompt.len, .reserved_tokens = prompt.len + steps, .native_draft = false });
            }
            st[i] = m.stats();
            m.requestEnd();
        }
        var differ: usize = 0;
        var scale: f32 = 0;
        for (logits[0], logits[1]) |want, got| for (want, got) |w, g| {
            try testing.expect(std.math.isFinite(w));
            scale = @max(scale, @abs(w));
            differ += @intFromBool(@as(u32, @bitCast(w)) != @as(u32, @bitCast(g)));
        };
        std.debug.print("glm snapshot bank: module at {d} decode / {d} prompt rows of 16: snapshot bank vs stream pack, the prompt and {d} steps: {d} of {d} logits differ (largest |logit| {d:.3}); expert misses {d} / {d}, records read {d} / {d} B\n", .{ rows[0], rows[1], steps, differ, (steps + 1) * 256, scale, st[0].expert_cache_misses, st[1].expert_cache_misses, st[0].expert_bytes_read, st[1].expert_bytes_read });
        try testing.expect(scale > 0.01);
        try testing.expectEqual(@as(usize, 0), differ);
        try testing.expectEqualSlices(u32, &toks[0], &toks[1]);
        try testing.expectEqual(st[0].expert_cache_misses, st[1].expert_cache_misses);
        try testing.expectEqual(st[0].expert_bytes_read, st[1].expert_bytes_read);
        if (rows[0] == 5) try testing.expect(st[1].expert_cache_misses > 0) else try testing.expectEqual(@as(u64, 0), st[1].transient_loads);
    }
}

const bill = @import("bill.zig");
const sdk_ext = @import("rt/streamed/sdk_ext.zig");

/// The affine bank at 4 bits (group 64): 75 routed layers of 256 records, one row a unit.
const affine4_slots: [75]glm.LayerSlots = @splat(.{ .record_bytes = 21_233_664, .n_records = 256 });

fn affine4Geometry() glm.Geometry {
    const seg = bank_mod.layerSegments(4, 6144, 2048).?;
    const record = bank_mod.logicalBytes(&seg);
    return .{ .layers = &affine4_slots, .widest_record = record, .widest_span = seg[bank_mod.gu_components].offset, .spec_record = record };
}

fn printBill(name: []const u8, in: bill.Inputs) void {
    const b = bill.billOf(in);
    const units = bill.maxUnits(in.bank);
    inline for (.{ bill.Phase.prompt, bill.Phase.decode }) |ph| {
        const t = b.terms(ph, units, units);
        const gb = struct {
            fn f(x: u64) f64 {
                return @as(f64, @floatFromInt(x)) / 1e9;
            }
        }.f;
        std.debug.print("GLM53-BILL {s} {s} (every expert resident, {d} units): slots {d:.2} transient {d:.2} residents {d:.2} mtp {d:.2} kv {d:.2} mtp_kv {d:.3} mtp_pending {d:.2} waves {d:.2} mlx_cache {d:.2}+{d:.2} pool {d:.2} host {d:.2} tables {d:.2} = {d:.2} GB ({d:.1} GiB)\n", .{ name, @tagName(ph), units, gb(t.slot_rows), gb(t.transient_rows), gb(t.residents), gb(t.mtp_residents), gb(t.kv), gb(t.mtp_kv), gb(t.mtp_pending), gb(t.waves), gb(t.mlx_cache), gb(t.mlx_cache_overshoot), gb(t.pool_staging), gb(t.host_side), gb(t.wire_tables), gb(t.sum()), @as(f64, @floatFromInt(t.sum())) / (1 << 30) });
    }
}

test "glm53 real shapes: the arch's own bill at 128K context on a 512 GiB box, the 4-bit affine bank and the 3.42 bpw EXL3 one, every expert resident" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.span(.GLM53_SYNTH_REAL) orelse return error.SkipZigTest;
    const a = testing.allocator;
    const text = try glm.testConfigJson(a, ",\"model.embed_tokens\":{\"group_size\":64,\"bits\":8},\"lm_head\":{\"group_size\":64,\"bits\":8}");
    defer a.free(text);
    var c = try glm.Config.parse(a, text, &glm.glm53, null);
    defer c.deinit(a);
    const ram: u64 = 512 << 30;
    for ([_]u32{ 32768, 131072 }) |ctx| for ([_]u32{ 8192, 32768 }) |out| {
        const cfg: settings.Config = .{ .max_context_tokens = ctx, .max_output_tokens = out, .mtp_depth = 3 };
        std.debug.print("GLM53-BILL ctx {d} max_output {d}\n", .{ ctx, out });
        // Affine 4-bit: the trunk at the box pack's mixed 4/8-bit residents (20.06 GB), the MTP lane as the box's.
        printBill("affine4", .{ .model = &c, .bank = affine4Geometry(), .resident_bytes = bill.box_exl3.resident_bytes, .stream = bill.streamShape(&cfg), .prompt_tokens = bill.servedContext(&cfg), .decode_positions = bill.maxPositions(&cfg), .mtp = bill.box_exl3.mtp, .dsa = true, .gemm = .affine, .select = bill.selectOf(&c), .prompt_cache = bill.prefillCacheBytes(ram) });
        printBill("exl3-3.42", .{ .model = &c, .bank = bill.box_exl3.geometry, .resident_bytes = bill.box_exl3.resident_bytes, .stream = bill.streamShape(&cfg), .prompt_tokens = bill.servedContext(&cfg), .decode_positions = bill.maxPositions(&cfg), .mtp = bill.box_exl3.mtp, .dsa = true, .gemm = .glm53, .select = bill.selectOf(&c), .prompt_cache = bill.prefillCacheBytes(ram) });
    };
}

// ── mlx-community/GLM-5.3-4bit @ 81ad9b73c6188f808737dbb52458f082d249dcbe, the pack on the 512 (pure host) ──

const cache_mod = @import("cache.zig");

/// The snapshot's `model.safetensors.index.json` (evidence dl/glm53-20261120): 3,481 tensors, `total_size` bytes.
const pack_tensors: u64 = 3481;
const pack_total_bytes: u64 = 418_320_895_488;
/// Its routed experts as the affine bank holds them: 75 layers x 256 records of 21,233,664 B.
const pack_expert_bytes: u64 = 75 * 256 * 21_233_664;

/// The 512's limits as the kit sets them: 512 GiB of RAM, wired limit 448 GiB, `--wired-margin-gib 4` (MLX's target
/// 444 GiB, the ramp rule).
const m512_ram: u64 = 512 << 30;
const m512_gpu_target: u64 = 444 << 30;
/// The rest of the box at the load, a generous reading (macOS and the kit's processes).
const m512_rest: u64 = 12_000_000_000;

fn gib(x: u64) f64 {
    return @as(f64, @floatFromInt(x)) / (1 << 30);
}

/// The pack's config: the release's dims, uniform 4-bit at group 64 (embedding and head too), the indexer affine.
fn packConfig(a: std.mem.Allocator) !glm.Config {
    const text = try glm.testConfigJson(a, "");
    defer a.free(text);
    var c = try glm.Config.parse(a, text, &glm.glm53, null);
    c.indexer_affine = true;
    return c;
}

const PackResidents = struct { tensors: u64, bytes: u64, buffers: u64 };

/// The pack's residents by the spec: their count, their bytes in the shards, and as MLX allocates them (page-rounded).
fn packResidents(a: std.mem.Allocator, c: *const glm.Config) !PackResidents {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const spec = try glm.residentSpec(arena.allocator(), c);
    var out: PackResidents = .{ .tensors = spec.len, .bytes = 0, .buffers = 0 };
    for (spec) |*p| {
        // As the pack stores them: the router's correction bias in f32, every other float in bf16.
        var n: u64 = if (std.mem.endsWith(u8, p.name, "e_score_correction_bias")) 4 else p.dtypes[0].size();
        for (p.shapeOf()) |d| n *= d;
        out.bytes += n;
        out.buffers += cache_mod.bufferBytes(n, std.heap.pageSize());
    }
    return out;
}

const PackArm = struct { cache_gib: ?u32, resident: bool };

/// The module's admission for the pack on the 512 at `ctx` / `max_output` under `arm`'s settings: the units the fill
/// takes and each phase's bill there (the box baseline apart).
const Admitted = struct { rows: sdk.Rows, prompt: bill.PhaseTerms, decode: bill.PhaseTerms, resident: bool };

fn admitPack(a: std.mem.Allocator, c: *const glm.Config, residents: u64, ctx: u32, max_output: u32, arm: PackArm) !Admitted {
    const cfg: settings.Config = .{ .max_context_tokens = ctx, .max_output_tokens = max_output, .prompt_cache_bytes = if (arm.cache_gib) |g| @as(u64, g) << 30 else null, .resident_scratch = if (arm.resident) true else null };
    var in: bill.Inputs = .{ .model = c, .bank = affine4Geometry(), .resident_bytes = residents, .stream = bill.streamShape(&cfg), .prompt_tokens = bill.servedContext(&cfg), .decode_positions = bill.maxPositions(&cfg), .mtp = null, .dsa = true, .gemm = .affine, .select = bill.selectOf(c), .prompt_cache = bill.promptCacheBytes(&cfg, m512_ram), .index_f32 = cfg.fusedDecode() };
    const target = bill.targetOf(m512_gpu_target, m512_ram, m512_rest);
    const units = bill.maxUnits(in.bank);
    // The module's rule (`residentScratchAdmitted`): the short scratch where the most units fit under its own bill.
    if (arm.resident and bill.residentScratchServes(in.bank)) {
        var r = in;
        r.resident_scratch = true;
        const mb = try bill.memoryBill(a, bill.billOf(r), null);
        defer mb.free(a);
        if (sdk.admit(mb, m512_rest, .{ .prompt = units, .decode = units }, target)) |_| {
            in = r;
        } else |_| {}
    }
    const b = bill.billOf(in);
    const mb = try bill.memoryBill(a, b, null);
    defer mb.free(a);
    const rows = try sdk.fill(mb, m512_rest, target, units, bill.min_fill_rows);
    return .{ .rows = rows, .prompt = b.terms(.prompt, rows.prompt, rows.prompt), .decode = b.terms(.decode, rows.decode, rows.prompt), .resident = in.resident_scratch };
}

test "glm53 pack: mlx-community GLM-5.3-4bit's tensors and bytes are the spec's with the indexer affine (3,481 tensors, 418,320,895,488 B), not with it as stored" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    var c = try packConfig(a);
    defer c.deinit(a);
    const r = try packResidents(a, &c);
    // 9 expert tensors a routed layer in the snapshot (gate / up / down x weight / scales / biases), the bank's here.
    try testing.expectEqual(pack_tensors, r.tensors + 75 * 9);
    try testing.expectEqual(pack_total_bytes, r.bytes + pack_expert_bytes);
    try testing.expectEqual(@as(u64, 10_634_546_688), r.bytes);
    // The spec every pack before it had (the indexer as stored) is not this pack: 2 tensors fewer on each of the 21
    // full layers per projection, and other bytes.
    c.indexer_affine = false;
    const stored = try packResidents(a, &c);
    try testing.expectEqual(r.tensors - 21 * 3 * 2, stored.tensors);
    try testing.expect(stored.bytes != r.bytes);
}

test "glm53 pack: on the 512 (448 GiB wired limit, margin 4) the GLM-5.3 4-bit pack holds every expert at 128K and 256K context with 32K output, and the settings buy the margin" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    var c = try packConfig(a);
    defer c.deinit(a);
    const res = (try packResidents(a, &c)).buffers;
    const arms = [_]PackArm{ .{ .cache_gib = null, .resident = false }, .{ .cache_gib = 4, .resident = false }, .{ .cache_gib = null, .resident = true }, .{ .cache_gib = 4, .resident = true } };
    var totals: [arms.len]u64 = undefined;
    for (arms, &totals) |arm, *tot| {
        const ad = try admitPack(a, &c, res, 131072, 32768, arm);
        tot.* = @max(ad.prompt.sum(), ad.decode.sum());
        std.debug.print("GLM53-PACK 128K/32K cache {d} GiB, resident scratch {s}: units {d}/{d}; prompt {d:.2} GiB (MLX {d:.2}: slots {d:.2} scratch {d:.2} residents {d:.2} kv {d:.2} waves {d:.2} cache {d:.2}+{d:.2}; host {d:.2}, tables {d:.2}); decode {d:.2} GiB (MLX {d:.2}, kv {d:.2}, waves {d:.2})\n", .{
            arm.cache_gib orelse 16,      if (ad.resident) "on" else "off", ad.rows.prompt,           ad.rows.decode,
            gib(ad.prompt.sum()),         gib(ad.prompt.wired()),           gib(ad.prompt.slot_rows), gib(ad.prompt.transient_rows),
            gib(ad.prompt.residents),     gib(ad.prompt.kv),                gib(ad.prompt.waves),     gib(ad.prompt.mlx_cache),
            gib(ad.prompt.mlx_cache_overshoot), gib(ad.prompt.pool_staging + ad.prompt.host_side), gib(ad.prompt.wire_tables), gib(ad.decode.sum()),
            gib(ad.decode.wired()),       gib(ad.decode.kv),                gib(ad.decode.waves),
        });
        // Every arm holds all 256 experts a layer in both phases, and resident scratch is on exactly where asked.
        try testing.expectEqual(sdk.Rows{ .prompt = 256, .decode = 256 }, ad.rows);
        try testing.expectEqual(arm.resident, ad.resident);
        // MLX's bytes (what the wired limit counts) stay under the 444 GiB ramp rule.
        try testing.expect(ad.prompt.wired() <= m512_gpu_target and ad.decode.wired() <= m512_gpu_target);
    }
    // The cache setting takes 12 GiB off the prompt phase, the short scratch the windows' 240 rows less one.
    try testing.expectEqual(@as(u64, 12 << 30), (try admitPack(a, &c, res, 131072, 32768, arms[0])).prompt.mlx_cache - (try admitPack(a, &c, res, 131072, 32768, arms[1])).prompt.mlx_cache);
    try testing.expectEqual(@as(u64, 239 * 21_233_664), (try admitPack(a, &c, res, 131072, 32768, arms[0])).prompt.transient_rows - (try admitPack(a, &c, res, 131072, 32768, arms[2])).prompt.transient_rows);
    // Served settings (cache 4 GiB, resident scratch): at least 20 GiB under the ramp rule in both phases.
    try testing.expect(totals[3] + (20 << 30) <= m512_gpu_target);
    try testing.expect(totals[3] < totals[1] and totals[1] < totals[0] and totals[3] < totals[2]);

    // 256K (DeepSeek's served context, and the Terminal-Bench leg's 258,048-token window) at 32K output: as upstream
    // bills it the prompt phase sits within a GiB of the rule; with the served settings it is 15 GiB or more under.
    {
        const up = try admitPack(a, &c, res, 262144, 32768, arms[0]);
        const served = try admitPack(a, &c, res, 262144, 32768, arms[3]);
        std.debug.print("GLM53-PACK 256K/32K as upstream: units {d}/{d}, prompt {d:.2} / decode {d:.2} GiB; served settings: units {d}/{d}, prompt {d:.2} / decode {d:.2} GiB (MLX {d:.2} / {d:.2})\n", .{ up.rows.prompt, up.rows.decode, gib(up.prompt.sum()), gib(up.decode.sum()), served.rows.prompt, served.rows.decode, gib(served.prompt.sum()), gib(served.decode.sum()), gib(served.prompt.wired()), gib(served.decode.wired()) });
        try testing.expectEqual(sdk.Rows{ .prompt = 256, .decode = 256 }, served.rows);
        try testing.expect(served.resident);
        try testing.expect(@max(served.prompt.sum(), served.decode.sum()) + (15 << 30) <= m512_gpu_target);
        try testing.expect(up.prompt.sum() + (3 << 30) > m512_gpu_target);
    }

    // The longest context that still holds every expert, per max_output, as upstream bills it and as served.
    for ([_]PackArm{ arms[0], arms[3] }) |arm| for ([_]u32{ 32768, 65536, 131072 }) |out| {
        var best: u32 = 0;
        var ctx: u32 = 8192;
        while (ctx <= 1 << 20) : (ctx += 8192) {
            const ad = admitPack(a, &c, res, ctx, out, arm) catch break;
            if (ad.rows.prompt != 256 or ad.rows.decode != 256) break;
            best = ctx;
        }
        const ad = try admitPack(a, &c, res, @max(best, 8192), out, arm);
        std.debug.print("GLM53-PACK longest context with every expert resident: cache {d} GiB, resident scratch {s}, max_output {d}: {d} tokens (prompt {d:.2} / decode {d:.2} GiB there)\n", .{ arm.cache_gib orelse 16, if (arm.resident) "on" else "off", out, best, gib(ad.prompt.sum()), gib(ad.decode.sum()) });
        try testing.expect(best >= 131072);
    };
}
