//! Tests for DeepSeek-V4.1 DSpark drafter delta loading (`--dspark-delta` / `MLX_SERVE_DSPARK_DELTA`):
//! - Fail-closed schema, foreign/frozen-expert, dropped-head (`rnn`/`selector`), and shape validation.
//! - Real gated LoRA B=7 DSpark delta 57-tensor schema validation.
//! - Exact numerical agreement against the Python reference (`hybrid/draft/kd/model_np.py` / `model_mlx.py`).
//! - Default-OFF bit-exactness, zero-init stock parity, native `B=7` (`R=8` verify), and MXFP8 + `shared_gu`
//!   preservation so fused M5 stage kernels (`stageInputFused`, `wq_b`, `stagebw`) remain active.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const fixture = @import("../deepseek_v4/fixture.zig");
const dsv41 = @import("deepseek_v41.zig");
const delta = @import("decode/dspark_delta.zig");
const env = @import("../../env.zig");
const Weights = @import("../../sdk/weights/resident.zig").Weights;

const testing = std.testing;
const A = mlx.mlx_array;

const VOCAB = 96;
const D = 256;
const INTER = 256;
const E = 8;
const STAGES = 2;
const DS_RANK = 16;
const RATIOS = [_]u8{ 0, 0, 2, 2, 2, 1, 1, 1 };
const KV = [_]usize{ 2, 5 };
const IX = [_]usize{ 2, 5, 7 };

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

const config_json = std.fmt.comptimePrint(
    \\{{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "bos_token_id": 0, "eos_token_id": 1,
    \\ "quantization": {{"group_size": 64, "bits": 8}},
    \\ "text_config": {{"model_type": "deepseek_v41_text", "vocab_size": {d}, "hidden_size": {d},
    \\  "moe_intermediate_size": {d}, "num_hidden_layers": 8, "num_attention_heads": 4, "num_key_value_heads": 1,
    \\  "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 64, "o_lora_rank": 32, "o_groups": 2, "swiglu_limit": 1.0,
    \\  "rms_norm_eps": 1e-20, "max_position_embeddings": 4096, "rope_theta": 10000.0,
    \\  "rope_scaling": {{"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64}},
    \\  "n_routed_experts": {d}, "n_shared_experts": 1, "num_experts_per_tok": 3, "scoring_func": "sqrtsoftplus",
    \\  "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 8,
    \\  "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1, 0, 0], "compress_rope_theta": 40000.0, "kv_source_layer_ids": [2, 5],
    \\  "index_source_layer_ids": [2, 5, 7], "index_n_heads": 8, "index_head_dim": 32, "index_topk": 4,
    \\  "candidate_source_layer_id": 5, "candidate_topk_blocks": 3, "candidate_block_size": 2, "hc_mult": 4,
    \\  "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "num_nextn_predict_layers": 2,
    \\  "dspark_block_size": 5, "dspark_noise_token_id": 95, "dspark_target_layer_ids": [2, 3],
    \\  "dspark_markov_rank": {d}, "dspark_n_routed_experts": {d}, "dspark_num_experts_per_tok": 3}}}}
, .{ VOCAB, D, INTER, E, DS_RANK, E });

const StEntry = struct { name: []const u8, dtype: []const u8, shape: []const u64, bytes: []const u8 };

fn writeSafetensorsWithMeta(a: std.mem.Allocator, meta_json: []const u8, entries: []const StEntry) ![]u8 {
    var hdr: std.ArrayList(u8) = .empty;
    try hdr.appendSlice(a, "{\"__metadata__\":");
    try hdr.appendSlice(a, meta_json);
    var off: u64 = 0;
    for (entries) |e| {
        const end = off + e.bytes.len;
        try hdr.print(a, ",\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ e.name, e.dtype });
        for (e.shape, 0..) |d, i| try hdr.print(a, "{s}{d}", .{ if (i == 0) "" else ",", d });
        try hdr.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ off, end });
        off = end;
    }
    try hdr.append(a, '}');
    while (hdr.items.len % 8 != 0) try hdr.append(a, ' ');

    var out: std.ArrayList(u8) = .empty;
    var lb: [8]u8 = undefined;
    std.mem.writeInt(u64, &lb, hdr.items.len, .little);
    try out.appendSlice(a, &lb);
    try out.appendSlice(a, hdr.items);
    for (entries) |e| try out.appendSlice(a, e.bytes);
    return out.items;
}

fn f32Bytes(a: std.mem.Allocator, count: usize, fill: f32, seed: u64, scale: f32) ![]const u8 {
    const vals = try a.alloc(f32, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const r = prng.random();
    for (vals) |*v| {
        v.* = if (scale == 0) fill else fill + (r.float(f32) * 2.0 - 1.0) * scale;
    }
    return std.mem.sliceAsBytes(vals);
}

fn detF32(a: std.mem.Allocator, count: usize, seed: f64, scale: f64) ![]f32 {
    const vals = try a.alloc(f32, count);
    for (vals, 0..) |*v, i| {
        const x: f64 = @as(f64, @floatFromInt(i)) * 0.37 + seed * 1.13;
        v.* = @floatCast(@sin(x) * scale);
    }
    return vals;
}

fn layer(p: *fixture.Pack, pfx: []const u8, ratio: u8, kv: bool, ix: bool) !void {
    const hd = 64;
    const ql = 64;
    const h = 4;
    const og = 2;
    const ol = 32;
    const ih = 8;
    const ihd = 32;
    var buf: [160]u8 = undefined;
    const at = struct {
        fn f(b: []u8, pf: []const u8, name: []const u8) ![]const u8 {
            return std.fmt.bufPrint(b, "{s}.{s}", .{ pf, name });
        }
    }.f;
    try fixture.hc(p, pfx, D);
    try p.norm(try at(&buf, pfx, "attn_norm.weight"), D);
    try p.norm(try at(&buf, pfx, "ffn_norm.weight"), D);
    try p.affine(try at(&buf, pfx, "attn.wq_a"), &.{ql}, D, 8, 64);
    try p.norm(try at(&buf, pfx, "attn.q_norm.weight"), ql);
    try p.affine(try at(&buf, pfx, "attn.wq_b"), &.{h * hd}, ql, 8, 64);
    try p.affine(try at(&buf, pfx, "attn.wkv"), &.{hd}, D, 8, 64);
    try p.norm(try at(&buf, pfx, "attn.kv_norm.weight"), hd);
    try p.dense(try at(&buf, pfx, "attn.wo_a.weight"), &.{ og * ol, h * hd / og }, 0.1, 0, true);
    try p.affine(try at(&buf, pfx, "attn.wo_b"), &.{D}, og * ol, 8, 64);
    try p.dense(try at(&buf, pfx, "attn.attn_sink"), &.{h}, 0.5, 0, false);
    if (kv) {
        try p.dense(try at(&buf, pfx, "attn.compressor.wkv.weight"), &.{ hd, D }, 0.09, 0, true);
        if (ratio > 1) try p.dense(try at(&buf, pfx, "attn.compressor.wgate.weight"), &.{ hd, D }, 0.09, 0, true);
        try p.norm(try at(&buf, pfx, "attn.compressor.norm.weight"), hd);
    }
    if (ix) {
        try p.affine(try at(&buf, pfx, "attn.indexer.wq_b"), &.{ih * ihd}, ql, 8, 64);
        try p.dense(try at(&buf, pfx, "attn.indexer.weights_proj.weight"), &.{ ih, D }, 0.09, 0, true);
        if (kv) {
            try p.dense(try at(&buf, pfx, "attn.indexer.wk.weight"), &.{ ihd, hd }, 0.12, 0, true);
            try p.norm(try at(&buf, pfx, "attn.indexer.k_norm.weight"), ihd);
        }
    }
    try p.dense(try at(&buf, pfx, "ffn.gate.weight"), &.{ E, D }, 0.09, 0, true);
    try p.dense(try at(&buf, pfx, "ffn.gate.bias"), &.{E}, 0.3, 0, false);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w1"), &.{INTER}, D, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w3"), &.{INTER}, D, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.shared_experts.w2"), &.{D}, INTER, 8, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.gate_proj"), &.{ E, INTER }, D, 4, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.up_proj"), &.{ E, INTER }, D, 4, 64);
    try p.affine(try at(&buf, pfx, "ffn.experts.down_proj"), &.{ E, D }, INTER, 4, 64);
}

fn basePack(a: std.mem.Allocator) !fixture.Pack {
    var p = fixture.Pack.init(a, 0xD7);
    var buf: [160]u8 = undefined;
    try p.affine("embed", &.{VOCAB}, D, 8, 64);
    try p.peaked("head", VOCAB, D, 8, 64, 5, 7, 1.0);
    try p.norm("norm.weight", D);
    for (RATIOS, 0..) |ratio, li| {
        var pb: [32]u8 = undefined;
        try layer(&p, try std.fmt.bufPrint(&pb, "layers.{d}", .{li}), ratio, std.mem.indexOfScalar(usize, &KV, li) != null, std.mem.indexOfScalar(usize, &IX, li) != null);
    }
    for (0..STAGES) |st| {
        var pb: [32]u8 = undefined;
        try layer(&p, try std.fmt.bufPrint(&pb, "mtp.{d}", .{st}), 0, false, false);
    }
    const last = STAGES - 1;
    try p.affine("mtp.0.main_proj", &.{D}, D * 2, 8, 64);
    try p.norm("mtp.0.main_norm.weight", D);
    try p.norm(try std.fmt.bufPrint(&buf, "mtp.{d}.norm.weight", .{last}), D);
    try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.embed.weight", .{last}), &.{ VOCAB, DS_RANK }, 0.05, 0, true);
    try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.markov_head.head.weight", .{last}), &.{ VOCAB, DS_RANK }, 0.05, 0, true);
    try p.dense(try std.fmt.bufPrint(&buf, "mtp.{d}.confidence_head.proj.weight", .{last}), &.{ 1, D + DS_RANK }, 0.1, 0, true);
    return p;
}

fn writePack(dir: std.Io.Dir, a: std.mem.Allocator, base: *const fixture.Pack) !void {
    const io = testing.io;
    try dir.writeFile(io, .{ .sub_path = "config.json", .data = config_json });
    try dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try base.bytes() });
    var idx: std.ArrayList(u8) = .empty;
    try idx.appendSlice(a, "{\"weight_map\":{");
    for (base.list.items, 0..) |t, i| try idx.print(a, "{s}\"{s}\":\"model.safetensors\"", .{ if (i == 0) "" else ",", t.name });
    try idx.appendSlice(a, "}}");
    try dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx.items });
}

const Loaded = struct {
    cfg: @import("config.zig").Config,
    w: @import("../../sdk/config/model.zig").Weights,
    s: mlx.mlx_stream,
    m: *dsv41.Dsv41Model,

    fn openWithAct(dir: []const u8, dspark: bool, act: mlx.mlx_dtype) !*Loaded {
        const gpa = testing.allocator;
        const io = testing.io;
        const l = try gpa.create(Loaded);
        errdefer gpa.destroy(l);
        l.cfg = try @import("../../sdk/testing/pack_config.zig").packConfig(@import("config.zig"), io, dir);
        l.w = try dsv41.loadPack(io, gpa, dir, false);
        errdefer l.w.deinit();
        l.s = mlx.gpuStream();
        l.m = try dsv41.init(gpa, &l.cfg, &l.w, l.s, .{ .act = act, .pack_dir = dir, .dspark = dspark });
        return l;
    }

    fn open(dir: []const u8, dspark: bool) !*Loaded {
        return openWithAct(dir, dspark, .float32);
    }

    fn close(l: *Loaded) void {
        l.m.deinit();
        _ = mlx.mlx_stream_free(l.s);
        l.w.deinit();
        testing.allocator.destroy(l);
    }
};

fn argmaxLast(l: A) !u32 {
    defer _ = mlx.mlx_array_free(l);
    const row = try dsv41.hostF32(l);
    defer testing.allocator.free(row);
    const v = row[row.len - VOCAB ..];
    var best: usize = 0;
    for (v, 0..) |x, k| if (x > v[best]) {
        best = k;
    };
    return @intCast(best);
}

const N = 48;

fn prompt() [32]u32 {
    var ids: [32]u32 = undefined;
    for (&ids, 0..) |*t, i| t.* = @intCast((i * 29 + 7) % 90 + 2);
    return ids;
}

fn serial(l: *Loaded, out: *[N]u32) !void {
    const gpa = testing.allocator;
    var st = try dsv41.initState(l.m, gpa);
    defer st.deinit();
    const ids = prompt();
    var tok = try argmaxLast(try dsv41.extend(l.m, gpa, &st, &ids, .last));
    for (out) |*o| {
        o.* = tok;
        tok = try argmaxLast(try dsv41.extend(l.m, gpa, &st, &.{tok}, .last));
    }
}

const DraftRun = struct {
    first_ids: []u32,
    first_conf: []f32,
    rounds: usize = 0,
    accepted: usize = 0,
};

fn runDraftedAtBlock(l: *Loaded, block: usize, out: *[N]u32) !DraftRun {
    const prev_b = l.m.ds_draft_block;
    l.m.ds_draft_block = if (block != l.m.ds_block) block else 0;
    defer l.m.ds_draft_block = prev_b;
    return runDrafted(l, out);
}

fn runDrafted(l: *Loaded, out: *[N]u32) !DraftRun {
    const gpa = testing.allocator;
    var st = try dsv41.initState(l.m, gpa);
    defer st.deinit();
    const ids = prompt();
    var tok = try argmaxLast(try dsv41.extend(l.m, gpa, &st, &ids, .last));
    l.m.ds_want_conf = true;
    var first_ids: []u32 = &.{};
    var first_conf: []f32 = &.{};
    {
        var d: [1]dsv41.DsparkDraft = undefined;
        try dsv41.dsparkDraftBatched(l.m, gpa, &.{&st}, &.{0}, &.{tok}, false, &d);
        defer d[0].deinit(gpa);
        first_ids = try gpa.dupe(u32, d[0].ids);
        first_conf = try gpa.dupe(f32, d[0].confidence);
    }
    errdefer {
        gpa.free(first_ids);
        gpa.free(first_conf);
    }
    var r: DraftRun = .{ .first_ids = first_ids, .first_conf = first_conf };
    var got: usize = 0;
    while (got < N) {
        var rd = try dsv41.dsparkRound(l.m, gpa, &st, tok, N - got - 1);
        defer rd.deinit(gpa);
        @memcpy(out[got .. got + rd.tokens.len], rd.tokens);
        got += rd.tokens.len;
        r.rounds += 1;
        r.accepted += rd.accepted;
        tok = rd.next_token;
    }
    return r;
}

test "dspark-delta validation refuses malformed, foreign, frozen-expert, and dropped rnn/selector files" {
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    const miss = try std.fmt.allocPrintSentinel(a, "{s}/does-not-exist.safetensors", .{dir}, 0);
    try testing.expectError(error.DsparkDeltaMissing, delta.validateFile(gpa, miss, 15));

    // Truncated file
    try tmp.dir.writeFile(io, .{ .sub_path = "trunc.safetensors", .data = "abc" });
    const trunc = try std.fmt.allocPrintSentinel(a, "{s}/trunc.safetensors", .{dir}, 0);
    try testing.expectError(error.DsparkDeltaFile, delta.validateFile(gpa, trunc, 15));

    // Bad schema
    const bad_schema = try writeSafetensorsWithMeta(a, "{\"schema\":\"wrong-v1\"}", &.{});
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_schema.safetensors", .data = bad_schema });
    try testing.expectError(error.DsparkDeltaSchema, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/bad_schema.safetensors", .{dir}, 0), 15));

    // Dropped & unknown head_types MUST be refused fail-closed
    for ([_][]const u8{ "bogus", "rnn", "selector", "viterbi" }) |ht| {
        const md = try std.fmt.allocPrint(a, "{{\"schema\":\"dspark-delta-v1\",\"head_type\":\"{s}\"}}", .{ht});
        const fnm = try std.fmt.allocPrint(a, "bad_ht_{s}.safetensors", .{ht});
        try tmp.dir.writeFile(io, .{ .sub_path = fnm, .data = try writeSafetensorsWithMeta(a, md, &.{}) });
        try testing.expectError(error.DsparkDeltaMeta, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, fnm }, 0), 15));
    }

    // Bad block_size
    const bad_blk = try writeSafetensorsWithMeta(a, "{\"schema\":\"dspark-delta-v1\",\"block_size\":\"16\"}", &.{});
    try tmp.dir.writeFile(io, .{ .sub_path = "bad_blk.safetensors", .data = bad_blk });
    try testing.expectError(error.DsparkDeltaMeta, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/bad_blk.safetensors", .{dir}, 0), 15));

    // Foreign trunk key refused
    const z4 = try f32Bytes(a, 4, 0.0, 1, 0.0);
    const foreign = try writeSafetensorsWithMeta(a, "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"vanilla\"}", &.{
        .{ .name = "layers.0.attn_norm.weight", .dtype = "F32", .shape = &.{4}, .bytes = z4 },
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "foreign.safetensors", .data = foreign });
    try testing.expectError(error.DsparkDeltaForeign, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/foreign.safetensors", .{dir}, 0), 15));

    // Dropped selector/rnn tensor keys refused even if metadata claims head_type="gated"
    for ([_][]const u8{ "mtp.2.selector.pred_codebook.weight", "mtp.2.markov_head.rnn_h_proj.weight", "mtp.2.markov_head.typo.weight" }) |badk| {
        const smuggled = try writeSafetensorsWithMeta(a, "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"gated\"}", &.{
            .{ .name = badk, .dtype = "F32", .shape = &.{4}, .bytes = z4 },
        });
        try tmp.dir.writeFile(io, .{ .sub_path = "smuggled.safetensors", .data = smuggled });
        try testing.expectError(error.DsparkDeltaForeign, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/smuggled.safetensors", .{dir}, 0), 15));
    }

    // Frozen routed expert tensor refused
    const frozen = try writeSafetensorsWithMeta(a, "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"vanilla\"}", &.{
        .{ .name = "mtp.0.ffn.experts.w1.weight", .dtype = "F32", .shape = &.{4}, .bytes = z4 },
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "frozen.safetensors", .data = frozen });
    try testing.expectError(error.DsparkDeltaFrozenExperts, delta.validateFile(gpa, try std.fmt.allocPrintSentinel(a, "{s}/frozen.safetensors", .{dir}, 0), 15));
}

test "dspark-delta real M4 Pass 2 gated:lora checkpoint schema (57 tensors, 14 metadata keys)" {
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    // Reference metadata and 57 tensor names for a gated LoRA B=7 DSpark delta checkpoint.
    const real_meta =
        \\{"schema":"dspark-delta-v1","base_model":"deepseek_v41","block_size":"7","head_type":"gated",
        \\"markov_rank":"256","selector_top_k":"16","selector_edge_weight":"1","selector_decode":"greedy",
        \\"lora_rank":"16","lora_alpha":"16","train_mode":"lora","n_stages":"3","dim":"5120","vocab_size":"129280"}
    ;
    const real_names = [_][]const u8{
        "mtp.0.attn.wkv.lora_a",
        "mtp.0.attn.wkv.lora_b",
        "mtp.0.attn.wo_b.lora_a",
        "mtp.0.attn.wo_b.lora_b",
        "mtp.0.attn.wq_a.lora_a",
        "mtp.0.attn.wq_a.lora_b",
        "mtp.0.attn.wq_b.lora_a",
        "mtp.0.attn.wq_b.lora_b",
        "mtp.0.attn_norm.weight",
        "mtp.0.ffn.shared_experts.w1.lora_a",
        "mtp.0.ffn.shared_experts.w1.lora_b",
        "mtp.0.ffn.shared_experts.w2.lora_a",
        "mtp.0.ffn.shared_experts.w2.lora_b",
        "mtp.0.ffn.shared_experts.w3.lora_a",
        "mtp.0.ffn.shared_experts.w3.lora_b",
        "mtp.0.ffn_norm.weight",
        "mtp.0.main_norm.weight",
        "mtp.0.main_proj.lora_a",
        "mtp.0.main_proj.lora_b",
        "mtp.1.attn.wkv.lora_a",
        "mtp.1.attn.wkv.lora_b",
        "mtp.1.attn.wo_b.lora_a",
        "mtp.1.attn.wo_b.lora_b",
        "mtp.1.attn.wq_a.lora_a",
        "mtp.1.attn.wq_a.lora_b",
        "mtp.1.attn.wq_b.lora_a",
        "mtp.1.attn.wq_b.lora_b",
        "mtp.1.attn_norm.weight",
        "mtp.1.ffn.shared_experts.w1.lora_a",
        "mtp.1.ffn.shared_experts.w1.lora_b",
        "mtp.1.ffn.shared_experts.w2.lora_a",
        "mtp.1.ffn.shared_experts.w2.lora_b",
        "mtp.1.ffn.shared_experts.w3.lora_a",
        "mtp.1.ffn.shared_experts.w3.lora_b",
        "mtp.1.ffn_norm.weight",
        "mtp.2.attn.wkv.lora_a",
        "mtp.2.attn.wkv.lora_b",
        "mtp.2.attn.wo_b.lora_a",
        "mtp.2.attn.wo_b.lora_b",
        "mtp.2.attn.wq_a.lora_a",
        "mtp.2.attn.wq_a.lora_b",
        "mtp.2.attn.wq_b.lora_a",
        "mtp.2.attn.wq_b.lora_b",
        "mtp.2.attn_norm.weight",
        "mtp.2.confidence_head.proj.weight",
        "mtp.2.ffn.shared_experts.w1.lora_a",
        "mtp.2.ffn.shared_experts.w1.lora_b",
        "mtp.2.ffn.shared_experts.w2.lora_a",
        "mtp.2.ffn.shared_experts.w2.lora_b",
        "mtp.2.ffn.shared_experts.w3.lora_a",
        "mtp.2.ffn.shared_experts.w3.lora_b",
        "mtp.2.ffn_norm.weight",
        "mtp.2.markov_head.embed.weight",
        "mtp.2.markov_head.gate_proj.bias",
        "mtp.2.markov_head.gate_proj.weight",
        "mtp.2.markov_head.head.weight",
        "mtp.2.norm.weight",
    };
    try testing.expectEqual(@as(usize, 57), real_names.len);

    var ents: [real_names.len]StEntry = undefined;
    const z4 = try f32Bytes(a, 4, 0.0, 1, 0.0);
    for (real_names, 0..) |nm, i| {
        try testing.expect(delta.isAllowedDeltaKey(nm));
        ents[i] = .{ .name = nm, .dtype = "F32", .shape = &.{4}, .bytes = z4 };
    }
    const bytes = try writeSafetensorsWithMeta(a, real_meta, &ents);
    try tmp.dir.writeFile(io, .{ .sub_path = "m4-p2-gated-lora-b7.safetensors", .data = bytes });
    const dpath = try std.fmt.allocPrintSentinel(a, "{s}/m4-p2-gated-lora-b7.safetensors", .{dir}, 0);

    const meta = try delta.validateFile(gpa, dpath, dsv41.VERIFY_MAX_DRAFTS);
    try testing.expectEqual(delta.HeadKind.gated, meta.head_kind);
    try testing.expectEqual(@as(usize, 7), meta.block_size);
    try testing.expectEqual(@as(usize, 16), meta.lora_rank);
    try testing.expectEqual(@as(f32, 16.0), meta.lora_alpha);
    try testing.expectEqual(@as(usize, 3), meta.n_stages);
    try testing.expectEqual(@as(usize, 5120), meta.dim);
    try testing.expectEqual(@as(usize, 129280), meta.vocab_size);
    try testing.expectEqual(@as(usize, 256), meta.markov_rank);
    try testing.expectEqual(@as(usize, 57), meta.tensor_count);
}

test "dspark-delta GPU: exact numerical parity vs Python hybrid/draft/kd reference (gated head + LoRA merge)" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    const gpa = testing.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();

    const PV: usize = 32;
    const PD: usize = 16;
    const PR: usize = 8;
    const PB: usize = 7;
    const PLORA: usize = 4;

    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    // 1. LoRA merge parity via `delta.patchLin`: y = x @ (W_base + (8.0/4) * lora_b @ lora_a)^T
    {
        var m: dsv41.Dsv41Model = undefined;
        m.gpa = gpa;
        m.s = s;
        m.act = .float32;
        m.owned = .empty;
        defer {
            for (m.owned.items) |x| _ = mlx.mlx_array_free(x);
            m.owned.deinit(gpa);
        }

        const x_vals = try detF32(a, PB * PD, 1, 0.5);
        const w_vals = try detF32(a, PD * PD, 2, 0.25);
        const la_vals = try detF32(a, PLORA * PD, 3, 0.2);
        const lb_vals = try detF32(a, PD * PLORA, 4, 0.2);

        const x_arr = mlx.mlx_array_new_data(x_vals.ptr, &[_]c_int{ PB, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(x_arr);
        const w_arr = mlx.mlx_array_new_data(w_vals.ptr, &[_]c_int{ PD, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(w_arr);

        var dw = Weights.init(gpa);
        defer dw.deinit();
        try dw.put("mtp.0.attn.wq_a.lora_a", mlx.mlx_array_new_data(la_vals.ptr, &[_]c_int{ PLORA, PD }, 2, .float32));
        try dw.put("mtp.0.attn.wq_a.lora_b", mlx.mlx_array_new_data(lb_vals.ptr, &[_]c_int{ PD, PLORA }, 2, .float32));

        var lin: dsv41.Lin = .{ .w = w_arr };
        const patched = try delta.patchLin(&m, &dw, &lin, "mtp.0.attn.wq_a", .{ .lora_rank = PLORA, .lora_alpha = 8.0 });
        try testing.expect(patched);

        var sc = dsv41.Scope.init(gpa, s);
        defer sc.deinit();
        const y = try lin.apply(&sc, x_arr);
        const y_host = try dsv41.hostF32(y);
        defer gpa.free(y_host);

        const want_first8 = [_]f32{ 0.6484894, 0.8055492, 0.6447335, 0.8274236, 1.1924973, 1.0270287, 0.3692471, -0.0267182 };
        var max_diff: f32 = 0;
        for (want_first8, 0..) |w, i| {
            const df = @abs(y_host[i] - w);
            if (df > max_diff) max_diff = df;
            try testing.expectApproxEqAbs(w, y_host[i], 1e-4);
        }
        var sum: f32 = 0;
        for (y_host) |v| sum += v;
        try testing.expectApproxEqAbs(@as(f32, 4.0309792), sum, 1e-3);
        std.debug.print("[dspark-delta] Python parity LoRA merge: max_diff={e:.2} sum={d:.6} PASS\n", .{ max_diff, sum });
    }

    // 2. Context-gated Markov head + confidence parity via `delta.runGatedHead`
    //    Exact reference computed by `hybrid/draft/kd/model_np.py` (`DSparkNumpyTrainer.draft_greedy`).
    {
        var m: dsv41.Dsv41Model = undefined;
        m.cfg.hidden_size = PD;
        m.vocab = PV;
        m.act = .float32;
        m.s = s;

        const flat_vals = try detF32(a, PB * PD, 5, 0.4);
        const normed_vals = try detF32(a, PB * PD, 12, 0.5);
        const head_vals = try detF32(a, PV * PD, 6, 1.2);
        const ew_vals = try detF32(a, PV * PR, 7, 0.6);
        const hw_vals = try detF32(a, PV * PR, 8, 0.6);
        const wg_vals = try detF32(a, PR * PD, 9, 0.3);
        const bg_vals = try detF32(a, PR, 10, 0.15);
        const conf_vals = try detF32(a, PD + PR, 11, 0.2);

        const flat_arr = mlx.mlx_array_new_data(flat_vals.ptr, &[_]c_int{ PB, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(flat_arr);
        const normed_arr = mlx.mlx_array_new_data(normed_vals.ptr, &[_]c_int{ PB, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(normed_arr);
        const head_arr = mlx.mlx_array_new_data(head_vals.ptr, &[_]c_int{ PV, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(head_arr);
        const ew_arr = mlx.mlx_array_new_data(ew_vals.ptr, &[_]c_int{ PV, PR }, 2, .float32);
        defer _ = mlx.mlx_array_free(ew_arr);
        const hw_arr = mlx.mlx_array_new_data(hw_vals.ptr, &[_]c_int{ PV, PR }, 2, .float32);
        defer _ = mlx.mlx_array_free(hw_arr);
        const wg_arr = mlx.mlx_array_new_data(wg_vals.ptr, &[_]c_int{ PR, PD }, 2, .float32);
        defer _ = mlx.mlx_array_free(wg_arr);
        const bg_arr = mlx.mlx_array_new_data(bg_vals.ptr, &[_]c_int{PR}, 1, .float32);
        defer _ = mlx.mlx_array_free(bg_arr);
        const conf_arr = mlx.mlx_array_new_data(conf_vals.ptr, &[_]c_int{ 1, PD + PR }, 2, .float32);
        defer _ = mlx.mlx_array_free(conf_arr);

        const ds: dsv41.DsparkW = .{
            .main_proj = .{ .w = .{ .ctx = null } },
            .main_norm = .{ .ctx = null },
            .norm = .{ .ctx = null },
            .markov_embed = ew_arr,
            .markov_head = hw_arr,
            .conf = conf_arr,
            .head_ext = .{ .kind = .gated, .gate_w = wg_arr, .gate_b = bg_arr },
        };

        var sc = dsv41.Scope.init(gpa, s);
        defer sc.deinit();
        const base_logits = try sc.reshape(try sc.matmul(normed_arr, try sc.t2(head_arr)), &.{ 1, PB, PV });
        const cur0 = try sc.ints(&.{5}, &.{1});
        const out = try delta.runGatedHead(&sc, &m, &ds, base_logits, flat_arr, cur0, 1, PB, true, true);
        const ev = mlx.mlx_vector_array_new_data(&out, out.len);
        defer _ = mlx.mlx_vector_array_free(ev);
        try mlx.check(mlx.mlx_eval(ev));

        const got_ids = (mlx.mlx_array_data_int32(out[0]) orelse return error.NoData)[0..PB];
        const got_confs = (mlx.mlx_array_data_float32(out[1]) orelse return error.NoData)[0..PB];
        const got_rows = (mlx.mlx_array_data_float32(out[2]) orelse return error.NoData)[0 .. PB * PV];

        const want_ids = [_]i32{ 15, 0, 19, 2, 21, 4, 23 };
        const want_logits = [_]f32{ 4.8982959, 5.5366125, 5.2991214, 5.4701099, 5.3770871, 5.4666576, 5.663619 };
        const want_confs = [_]f32{ 0.5237665, 0.2136546, 0.0576021, -0.1065101, -0.3016942, -0.345487, -0.4155914 };

        try testing.expectEqualSlices(i32, &want_ids, got_ids);
        var max_l: f32 = 0;
        var max_c: f32 = 0;
        for (0..PB) |k| {
            const top = got_rows[k * PV + @as(usize, @intCast(got_ids[k]))];
            max_l = @max(max_l, @abs(top - want_logits[k]));
            max_c = @max(max_c, @abs(got_confs[k] - want_confs[k]));
            try testing.expectApproxEqAbs(want_logits[k], top, 1e-4);
            try testing.expectApproxEqAbs(want_confs[k], got_confs[k], 1e-4);
        }
        std.debug.print("[dspark-delta] Python parity gated B=7: ids 7/7 exact, max_logit_diff={e:.2}, max_conf_diff={e:.2} PASS\n", .{ max_l, max_c });
    }
}

test "dspark-delta GPU: zero-init parity, native B=7 (R=8), LoRA, and vanilla/gated produce bit-identical verify output" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var base = try basePack(a);
    try writePack(tmp.dir, a, &base);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var ov = env.override(.MLX_SERVE_DSPARK_DELTA, null);
    defer ov.restore();

    // 1. Exact drafting-off serial reference tokens
    var want: [N]u32 = undefined;
    {
        const off = try Loaded.open(dir, false);
        defer off.close();
        try serial(off, &want);
    }

    // 2. Stock DSpark (delta unset, ds_block == 5)
    var stock_out: [N]u32 = undefined;
    var stock_ids: []u32 = &.{};
    defer gpa.free(stock_ids);
    var stock_arith: u64 = 0;
    {
        const stk = try Loaded.open(dir, true);
        defer stk.close();
        try testing.expectEqual(@as(usize, 5), stk.m.ds_block);
        stock_arith = dsv41.snapshotArithmetic(stk.m);
        const dr = try runDrafted(stk, &stock_out);
        defer gpa.free(dr.first_conf);
        stock_ids = dr.first_ids;
        try testing.expectEqualSlices(u32, &want, &stock_out);
    }

    // 2b. Bad model geometry metadata (wrong dim) refused at apply()
    {
        const bad_dim = try writeSafetensorsWithMeta(
            a,
            "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"vanilla\",\"dim\":\"5120\"}",
            &.{},
        );
        try tmp.dir.writeFile(io, .{ .sub_path = "delta-baddim.safetensors", .data = bad_dim });
        const dpath = try std.fmt.allocPrintSentinel(a, "{s}/delta-baddim.safetensors", .{dir}, 0);
        var ov_bad = env.override(.MLX_SERVE_DSPARK_DELTA, dpath);
        defer ov_bad.restore();
        try testing.expectError(error.DsparkDeltaShape, Loaded.open(dir, true));
    }

    // 3. Zero-init gated + post_lora + stage LoRA delta at block_size=5 -> MUST match stock drafts bit-for-bit!
    {
        const entries = [_]StEntry{
            .{ .name = "mtp.1.markov_head.gate_proj.weight", .dtype = "F32", .shape = &.{ DS_RANK, D }, .bytes = try f32Bytes(a, DS_RANK * D, 0.0, 1, 0.0) },
            .{ .name = "mtp.1.markov_head.gate_proj.bias", .dtype = "F32", .shape = &.{DS_RANK}, .bytes = try f32Bytes(a, DS_RANK, 0.0, 1, 0.0) },
            .{ .name = "mtp.1.post_lora.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 2, 0.1) },
            .{ .name = "mtp.1.post_lora.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 3, 0.0) },
            .{ .name = "mtp.0.attn.wq_a.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 4, 0.1) },
            .{ .name = "mtp.0.attn.wq_a.lora_b", .dtype = "F32", .shape = &.{ 64, 4 }, .bytes = try f32Bytes(a, 64 * 4, 0.0, 5, 0.0) },
        };
        const bytes = try writeSafetensorsWithMeta(
            a,
            "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"gated\",\"block_size\":\"5\",\"lora_rank\":\"4\",\"lora_alpha\":\"4.0\"}",
            &entries,
        );
        try tmp.dir.writeFile(io, .{ .sub_path = "delta-zero.safetensors", .data = bytes });
        const dpath = try std.fmt.allocPrintSentinel(a, "{s}/delta-zero.safetensors", .{dir}, 0);
        var ov_z = env.override(.MLX_SERVE_DSPARK_DELTA, dpath);
        defer ov_z.restore();

        const mdl = try Loaded.open(dir, true);
        defer mdl.close();
        try testing.expectEqual(@as(usize, 5), mdl.m.ds_block);
        try testing.expect(dsv41.snapshotArithmetic(mdl.m) != stock_arith);
        var got_out: [N]u32 = undefined;
        const dr = try runDrafted(mdl, &got_out);
        defer gpa.free(dr.first_ids);
        defer gpa.free(dr.first_conf);
        try testing.expectEqualSlices(u32, &want, &got_out);
        try testing.expectEqualSlices(u32, stock_ids, dr.first_ids);
    }

    // 4. Non-zero deltas at NATIVE B=7 (`R = 8` verify rows) across `vanilla` and `gated` + full stage LoRA
    const Case = struct { name: []const u8, meta: []const u8, kind: delta.HeadKind };
    const cases = [_]Case{
        .{ .name = "vanilla", .meta = "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"vanilla\",\"block_size\":\"7\",\"lora_rank\":\"4\",\"lora_alpha\":\"8.0\",\"n_stages\":\"2\",\"dim\":\"256\",\"vocab_size\":\"96\",\"markov_rank\":\"16\"}", .kind = .vanilla },
        .{ .name = "gated", .meta = "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"gated\",\"block_size\":\"7\",\"lora_rank\":\"4\",\"lora_alpha\":\"8.0\",\"n_stages\":\"2\",\"dim\":\"256\",\"vocab_size\":\"96\",\"markov_rank\":\"16\"}", .kind = .gated },
    };

    for (cases, 0..) |cs, ci_idx| {
        var ents: std.ArrayList(StEntry) = .empty;
        try ents.append(a, .{ .name = "mtp.0.main_proj.lora_a", .dtype = "F32", .shape = &.{ 4, D * 2 }, .bytes = try f32Bytes(a, 4 * D * 2, 0.0, 50 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.main_proj.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 60 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.1.post_lora.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 100 + ci_idx, 0.15) });
        try ents.append(a, .{ .name = "mtp.1.post_lora.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 200 + ci_idx, 0.15) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w1.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 300 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w1.lora_b", .dtype = "F32", .shape = &.{ INTER, 4 }, .bytes = try f32Bytes(a, INTER * 4, 0.0, 400 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w3.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 410 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w3.lora_b", .dtype = "F32", .shape = &.{ INTER, 4 }, .bytes = try f32Bytes(a, INTER * 4, 0.0, 420 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w2.lora_a", .dtype = "F32", .shape = &.{ 4, INTER }, .bytes = try f32Bytes(a, 4 * INTER, 0.0, 430 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.0.ffn.shared_experts.w2.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 440 + ci_idx, 0.05) });
        try ents.append(a, .{ .name = "mtp.1.confidence_head.proj.weight", .dtype = "F32", .shape = &.{ 1, D + DS_RANK }, .bytes = try f32Bytes(a, D + DS_RANK, 0.0, 500 + ci_idx, 0.05) });

        switch (cs.kind) {
            .vanilla => {
                try ents.append(a, .{ .name = "mtp.1.markov_head.embed.weight", .dtype = "F32", .shape = &.{ VOCAB, DS_RANK }, .bytes = try f32Bytes(a, VOCAB * DS_RANK, 0.0, 600, 0.4) });
                try ents.append(a, .{ .name = "mtp.1.markov_head.head.weight", .dtype = "F32", .shape = &.{ VOCAB, DS_RANK }, .bytes = try f32Bytes(a, VOCAB * DS_RANK, 0.0, 601, 0.4) });
            },
            .gated => {
                try ents.append(a, .{ .name = "mtp.1.markov_head.gate_proj.weight", .dtype = "F32", .shape = &.{ DS_RANK, D }, .bytes = try f32Bytes(a, DS_RANK * D, 0.0, 610, 0.2) });
                try ents.append(a, .{ .name = "mtp.1.markov_head.gate_proj.bias", .dtype = "F32", .shape = &.{DS_RANK}, .bytes = try f32Bytes(a, DS_RANK, 0.1, 611, 0.1) });
            },
        }

        const fname = try std.fmt.allocPrint(a, "delta-{s}.safetensors", .{cs.name});
        const bytes = try writeSafetensorsWithMeta(a, cs.meta, ents.items);
        try tmp.dir.writeFile(io, .{ .sub_path = fname, .data = bytes });
        const dpath = try std.fmt.allocPrintSentinel(a, "{s}/{s}", .{ dir, fname }, 0);
        var ov_c = env.override(.MLX_SERVE_DSPARK_DELTA, dpath);
        defer ov_c.restore();

        const mdl = try Loaded.open(dir, true);
        defer mdl.close();
        // Pack base ds_block (5) MUST be preserved so --dspark-grow 7 / GrowGate / dynamic B in {3,5,7} work!
        try testing.expectEqual(@as(usize, 5), mdl.m.ds_block);
        try testing.expect(mdl.m.hasDsparkDelta());

        for ([_]usize{ 3, 5, 7 }) |blk| {
            var got_out: [N]u32 = undefined;
            const dr = try runDraftedAtBlock(mdl, blk, &got_out);
            defer gpa.free(dr.first_ids);
            defer gpa.free(dr.first_conf);

            try testing.expectEqual(blk + 1, dr.first_ids.len);
            try testing.expectEqual(blk, dr.first_conf.len);
            for (dr.first_conf) |cf| try testing.expect(std.math.isFinite(cf));
            try testing.expectEqualSlices(u32, &want, &got_out);
            std.debug.print("[dspark-delta] {s} B={d} (R={d}): rounds={d} accepted={d} exact=48/48\n", .{ cs.name, blk, blk + 1, dr.rounds, dr.accepted });
        }
    }
}

test "dspark-delta GPU: MXFP8 LoRA merge preserves MXFP8 format and re-fuses shared_gu in bf16" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    const gpa = testing.allocator;
    const io = testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var base = try basePack(a);
    try writePack(tmp.dir, a, &base);
    var pbuf: [512]u8 = undefined;
    const dir = pbuf[0..try tmp.dir.realPath(io, &pbuf)];

    var ov = env.override(.MLX_SERVE_DSPARK_DELTA, null);
    defer ov.restore();

    const mdl = try Loaded.openWithAct(dir, true, .bfloat16);
    defer mdl.close();

    // Convert stage 0 wq_a, wq_b, wkv, shared_gu (w1+w3), shared[2] to MXFP8 to mirror live 512 lossless pack.
    const ly = &mdl.m.layers[mdl.m.n_layers];
    const toMxfp8 = struct {
        fn f(m: *dsv41.Dsv41Model, lin: dsv41.Lin) !dsv41.Lin {
            var deq = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(deq);
            if (lin.s.ctx != null) {
                try mlx.check(mlx.mlx_dequantize(&deq, lin.w, lin.s, lin.b, mlx.mlx_optional_int.some(@intCast(lin.qp.group_size)), mlx.mlx_optional_int.some(@intCast(lin.qp.bits)), lin.qp.mode.cstr(), .{ .ctx = null }, .{ .value = .bfloat16, .has_value = true }, m.s));
            } else {
                try mlx.check(mlx.mlx_astype(&deq, lin.w, .bfloat16, m.s));
            }
            var qv = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(qv);
            try mlx.check(mlx.mlx_quantize(&qv, deq, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(8), "mxfp8", .{ .ctx = null }, m.s));
            var qw = mlx.mlx_array_new();
            var qs = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_vector_array_get(&qw, qv, 0));
            try mlx.check(mlx.mlx_vector_array_get(&qs, qv, 1));
            const ow = try m.own(qw);
            const os = try m.own(qs);
            const pair = [_]A{ ow, os };
            const ev = mlx.mlx_vector_array_new_data(&pair, 2);
            defer _ = mlx.mlx_vector_array_free(ev);
            try mlx.check(mlx.mlx_eval(ev));
            return .{ .w = ow, .s = os, .qp = .{ .bits = 8, .group_size = 32, .mode = .mxfp8 } };
        }
    }.f;

    ly.wq_a = try toMxfp8(mdl.m, ly.wq_a);
    ly.wq_b = try toMxfp8(mdl.m, ly.wq_b);
    ly.wkv = try toMxfp8(mdl.m, ly.wkv);
    ly.shared_gu = try toMxfp8(mdl.m, ly.shared_gu.?);
    ly.shared[2] = try toMxfp8(mdl.m, ly.shared[2]);

    // 1) Zero-init MXFP8 gated:lora delta: must preserve MXFP8 + shared_gu AND produce bit-identical drafts!
    var want_bf16: [N]u32 = undefined;
    const stock_dr = try runDrafted(mdl, &want_bf16);
    defer gpa.free(stock_dr.first_ids);
    defer gpa.free(stock_dr.first_conf);

    const zero_entries = [_]StEntry{
        .{ .name = "mtp.0.attn.wq_a.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 71, 0.1) },
        .{ .name = "mtp.0.attn.wq_a.lora_b", .dtype = "F32", .shape = &.{ 64, 4 }, .bytes = try f32Bytes(a, 64 * 4, 0.0, 72, 0.0) },
        .{ .name = "mtp.0.ffn.shared_experts.w1.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 73, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w1.lora_b", .dtype = "F32", .shape = &.{ INTER, 4 }, .bytes = try f32Bytes(a, INTER * 4, 0.0, 74, 0.0) },
        .{ .name = "mtp.0.ffn.shared_experts.w3.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 75, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w3.lora_b", .dtype = "F32", .shape = &.{ INTER, 4 }, .bytes = try f32Bytes(a, INTER * 4, 0.0, 76, 0.0) },
        .{ .name = "mtp.0.ffn.shared_experts.w2.lora_a", .dtype = "F32", .shape = &.{ 4, INTER }, .bytes = try f32Bytes(a, 4 * INTER, 0.0, 77, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w2.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 78, 0.0) },
        .{ .name = "mtp.1.markov_head.gate_proj.weight", .dtype = "F32", .shape = &.{ DS_RANK, D }, .bytes = try f32Bytes(a, DS_RANK * D, 0.0, 79, 0.0) },
        .{ .name = "mtp.1.markov_head.gate_proj.bias", .dtype = "F32", .shape = &.{DS_RANK}, .bytes = try f32Bytes(a, DS_RANK, 0.0, 80, 0.0) },
    };
    const zbytes = try writeSafetensorsWithMeta(
        a,
        "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"gated\",\"block_size\":\"5\",\"lora_rank\":\"4\",\"lora_alpha\":\"4.0\"}",
        &zero_entries,
    );
    try tmp.dir.writeFile(io, .{ .sub_path = "mxfp8-zero.safetensors", .data = zbytes });
    const zpath = try std.fmt.allocPrintSentinel(a, "{s}/mxfp8-zero.safetensors", .{dir}, 0);
    try delta.apply(mdl.m, zpath);

    // Every MXFP8 linear & fused shared_gu MUST remain MXFP8 so fused M5 stage kernels stay engaged!
    try testing.expect(ly.wq_a.s.ctx != null and ly.wq_a.qp.mode == .mxfp8);
    try testing.expect(ly.wq_b.s.ctx != null and ly.wq_b.qp.mode == .mxfp8);
    try testing.expect(ly.wkv.s.ctx != null and ly.wkv.qp.mode == .mxfp8);
    try testing.expect(ly.shared_gu != null and ly.shared_gu.?.s.ctx != null and ly.shared_gu.?.qp.mode == .mxfp8);
    try testing.expect(ly.shared[2].s.ctx != null and ly.shared[2].qp.mode == .mxfp8);

    var zero_out: [N]u32 = undefined;
    const zero_dr = try runDrafted(mdl, &zero_out);
    defer gpa.free(zero_dr.first_ids);
    defer gpa.free(zero_dr.first_conf);
    try testing.expectEqualSlices(u32, &want_bf16, &zero_out);
    try testing.expectEqualSlices(u32, stock_dr.first_ids, zero_dr.first_ids);

    // 2) Non-zero MXFP8 gated:lora across dynamic B in {3, 5, 7} -> preserves ds_block=5, MXFP8 + shared_gu AND exact verify output!
    const nz_entries = [_]StEntry{
        .{ .name = "mtp.0.attn.wq_a.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 81, 0.1) },
        .{ .name = "mtp.0.attn.wq_a.lora_b", .dtype = "F32", .shape = &.{ 64, 4 }, .bytes = try f32Bytes(a, 64 * 4, 0.0, 82, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w1.lora_a", .dtype = "F32", .shape = &.{ 4, D }, .bytes = try f32Bytes(a, 4 * D, 0.0, 83, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w1.lora_b", .dtype = "F32", .shape = &.{ INTER, 4 }, .bytes = try f32Bytes(a, INTER * 4, 0.0, 84, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w2.lora_a", .dtype = "F32", .shape = &.{ 4, INTER }, .bytes = try f32Bytes(a, 4 * INTER, 0.0, 85, 0.1) },
        .{ .name = "mtp.0.ffn.shared_experts.w2.lora_b", .dtype = "F32", .shape = &.{ D, 4 }, .bytes = try f32Bytes(a, D * 4, 0.0, 86, 0.1) },
        .{ .name = "mtp.1.markov_head.gate_proj.weight", .dtype = "F32", .shape = &.{ DS_RANK, D }, .bytes = try f32Bytes(a, DS_RANK * D, 0.0, 87, 0.2) },
        .{ .name = "mtp.1.markov_head.gate_proj.bias", .dtype = "F32", .shape = &.{DS_RANK}, .bytes = try f32Bytes(a, DS_RANK, 0.1, 88, 0.1) },
    };
    const nzbytes = try writeSafetensorsWithMeta(
        a,
        "{\"schema\":\"dspark-delta-v1\",\"head_type\":\"gated\",\"block_size\":\"7\",\"lora_rank\":\"4\",\"lora_alpha\":\"8.0\"}",
        &nz_entries,
    );
    try tmp.dir.writeFile(io, .{ .sub_path = "mxfp8-nz.safetensors", .data = nzbytes });
    const nzpath = try std.fmt.allocPrintSentinel(a, "{s}/mxfp8-nz.safetensors", .{dir}, 0);
    try delta.apply(mdl.m, nzpath);

    try testing.expectEqual(@as(usize, 5), mdl.m.ds_block);
    try testing.expect(mdl.m.hasDsparkDelta());
    try testing.expect(ly.wq_a.s.ctx != null and ly.wq_a.qp.mode == .mxfp8);
    try testing.expect(ly.shared_gu != null and ly.shared_gu.?.s.ctx != null and ly.shared_gu.?.qp.mode == .mxfp8);
    try testing.expect(ly.shared[2].s.ctx != null and ly.shared[2].qp.mode == .mxfp8);

    for ([_]usize{ 3, 5, 7 }) |blk| {
        var nz_out: [N]u32 = undefined;
        const nz_dr = try runDraftedAtBlock(mdl, blk, &nz_out);
        defer gpa.free(nz_dr.first_ids);
        defer gpa.free(nz_dr.first_conf);
        try testing.expectEqual(blk + 1, nz_dr.first_ids.len);
        try testing.expectEqual(blk, nz_dr.first_conf.len);
        try testing.expectEqualSlices(u32, &want_bf16, &nz_out);
    }
    std.debug.print("[dspark-delta] MXFP8 bf16 zero-init=exact & B in {{3,5,7}} shared_gu=preserved exact=48/48 PASS\n", .{});
}
