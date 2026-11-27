//! Regression tests for mixed hot+cold hybrid packs (`!hy.all_hot_resident`) in compiled decode-width
//! stretches (`L = 9..16` through `RegionBody(.ffn)` and `ffnStretch` under ablation) and clean hybrid
//! teardown (`Dsv41Model.deinit` freeing `Hybrid` once and skipping unevaluated `cold_stats` on a thread
//! with no GPU stream). Metal only.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const fixture = @import("../deepseek_v4/fixture.zig");
const dsv41 = @import("deepseek_v41.zig");
const ablation = @import("ablation.zig");
const hybrid = @import("../../sdk/weights/hybrid.zig");
const model = @import("../../sdk/config/model.zig");

const testing = std.testing;

const D = 128;
const INTER = 128;
const E: u32 = 8;
const VOCAB = 96;
const RATIOS = [_]u8{ 0, 0, 2, 2, 2, 1, 1, 1 };
const KV = [_]usize{ 2, 5 };
const IX = [_]usize{ 2, 5, 7 };

fn configJson(a: std.mem.Allocator) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "bos_token_id": 0, "eos_token_id": 1,
        \\ "quantization": {{"group_size": 32, "bits": 8, "mode": "mxfp8"}},
        \\ "text_config": {{"model_type": "deepseek_v41_text", "vocab_size": {d}, "hidden_size": {d},
        \\  "moe_intermediate_size": {d}, "num_hidden_layers": {d}, "num_attention_heads": 4, "num_key_value_heads": 1,
        \\  "head_dim": 64, "qk_rope_head_dim": 16, "q_lora_rank": 64, "o_lora_rank": 32, "o_groups": 2, "hidden_act": "silu", "swiglu_limit": 10.0,
        \\  "rms_norm_eps": 1e-20, "attention_bias": false, "tie_word_embeddings": false,
        \\  "max_position_embeddings": 128, "rope_theta": 10000.0,
        \\  "rope_scaling": {{"rope_type": "yarn", "factor": 4, "beta_fast": 32, "beta_slow": 1, "original_max_position_embeddings": 64}},
        \\  "n_routed_experts": {d}, "n_shared_experts": 1, "num_experts_per_tok": 3, "scoring_func": "sqrtsoftplus",
        \\  "topk_method": "noaux_tc", "norm_topk_prob": true, "routed_scaling_factor": 1.5, "sliding_window": 8,
        \\  "compress_ratios": [0, 0, 2, 2, 2, 1, 1, 1], "compress_rope_theta": 40000.0, "kv_source_layer_ids": [2, 5],
        \\  "index_source_layer_ids": [2, 5, 7], "index_n_heads": 8, "index_head_dim": 32, "index_topk": 64,
        \\  "candidate_source_layer_id": 5, "candidate_topk_blocks": 32, "candidate_block_size": 2, "hc_mult": 4,
        \\  "hc_sinkhorn_iters": 20, "hc_eps": 1e-6, "engram_layer_ids": [], "engram_num_embeddings": [],
        \\  "engram_max_ngram_size": 2, "engram_vocab_size": 50, "engram_n_heads": 1, "engram_head_dim": 64,
        \\  "engram_pad_token_id": 2, "engram_compressed_vocab_size": {d}, "num_nextn_predict_layers": 0}}}}
    , .{ VOCAB, D, INTER, RATIOS.len, E, VOCAB });
}

const Experts = struct {
    w: [RATIOS.len][3][]u8,
    s: [RATIOS.len][3][]u8,

    fn init(a: std.mem.Allocator, seed: u64) !Experts {
        var x: Experts = undefined;
        var rnd = std.Random.DefaultPrng.init(seed);
        for (0..RATIOS.len) |l| for (0..3) |p| {
            const out: usize = if (p == 2) D else INTER;
            const in: usize = if (p == 2) INTER else D;
            x.w[l][p] = try a.alloc(u8, E * out * in / 2);
            x.s[l][p] = try a.alloc(u8, E * out * in / 32);
            for (x.w[l][p]) |*b| b.* = rnd.random().int(u8);
            for (x.s[l][p]) |*b| b.* = @as(u8, 123) + rnd.random().int(u1);
        };
        return x;
    }

    fn put(x: *const Experts, p: *fixture.Pack, l: usize) !void {
        const names = [_][]const u8{ "w1", "w3", "w2" };
        for (names, 0..) |n, pi| {
            const out: u64 = if (pi == 2) D else INTER;
            const in: u64 = if (pi == 2) INTER else D;
            var buf: [96]u8 = undefined;
            try p.put(try std.fmt.bufPrint(&buf, "layers.{d}.ffn.experts.{s}.weight", .{ l, n }), "U32", &.{ E, out, in / 8 }, x.w[l][pi]);
            try p.put(try std.fmt.bufPrint(&buf, "layers.{d}.ffn.experts.{s}.scales", .{ l, n }), "U8", &.{ E, out, in / 32 }, x.s[l][pi]);
        }
    }

    fn ggmlMxfp4(x: *const Experts, a: std.mem.Allocator, l: usize, pi: usize, e: usize) ![]u8 {
        const out: usize = if (pi == 2) D else INTER;
        const in: usize = if (pi == 2) INTER else D;
        const codes = x.w[l][pi][e * out * in / 2 ..][0 .. out * in / 2];
        const scales = x.s[l][pi][e * out * in / 32 ..][0 .. out * in / 32];
        const rows = try a.alloc(u8, out * in / 32 * 17);
        for (0..out * in / 32) |g| {
            const blk = rows[g * 17 ..][0..17];
            blk[0] = scales[g];
            var v: [32]u8 = undefined;
            for (0..32) |i| {
                const byte = codes[g * 16 + i / 2];
                v[i] = if (i % 2 == 0) byte & 15 else byte >> 4;
            }
            for (0..16) |j| blk[1 + j] = v[j] | (v[j + 16] << 4);
        }
        return rows;
    }
};

fn trunkWeights(a: std.mem.Allocator, seed: u64, x: *const Experts) ![]u8 {
    const hd = 64;
    const ql = 64;
    const h = 4;
    const og = 2;
    const ol = 32;
    const ih = 8;
    const ihd = 32;
    var p = fixture.Pack.init(a, seed);
    var buf: [160]u8 = undefined;
    try p.dense("embed.weight", &.{ VOCAB, D }, 0.5, 0, true);
    try p.dense("head.weight", &.{ VOCAB, D }, 0.1, 0, true);
    try p.norm("norm.weight", D);
    for (RATIOS, 0..) |ratio, li| {
        var pfx_buf: [32]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&pfx_buf, "layers.{d}", .{li});
        const at = struct {
            fn f(b: []u8, pf: []const u8, name: []const u8) ![]const u8 {
                return std.fmt.bufPrint(b, "{s}.{s}", .{ pf, name });
            }
        }.f;
        try fixture.hc(&p, pfx, D);
        try p.norm(try at(&buf, pfx, "attn_norm.weight"), D);
        try p.norm(try at(&buf, pfx, "ffn_norm.weight"), D);
        try p.mxfp8(try at(&buf, pfx, "attn.wq_a"), &.{ql}, D);
        try p.norm(try at(&buf, pfx, "attn.q_norm.weight"), ql);
        try p.mxfp8(try at(&buf, pfx, "attn.wq_b"), &.{h * hd}, ql);
        try p.mxfp8(try at(&buf, pfx, "attn.wkv"), &.{hd}, D);
        try p.norm(try at(&buf, pfx, "attn.kv_norm.weight"), hd);
        try p.mxfp8(try at(&buf, pfx, "attn.wo_a"), &.{og * ol}, h * hd / og);
        try p.mxfp8(try at(&buf, pfx, "attn.wo_b"), &.{D}, og * ol);
        try p.dense(try at(&buf, pfx, "attn.attn_sink"), &.{h}, 0.5, 0, false);
        const kv = std.mem.indexOfScalar(usize, &KV, li) != null;
        const ix = std.mem.indexOfScalar(usize, &IX, li) != null;
        if (kv) {
            try p.dense(try at(&buf, pfx, "attn.compressor.wkv.weight"), &.{ hd, D }, 0.09, 0, true);
            if (ratio > 1) try p.dense(try at(&buf, pfx, "attn.compressor.wgate.weight"), &.{ hd, D }, 0.09, 0, true);
            try p.norm(try at(&buf, pfx, "attn.compressor.norm.weight"), hd);
            try p.dense(try at(&buf, pfx, "attn.indexer.wk.weight"), &.{ ihd, hd }, 0.12, 0, true);
            try p.norm(try at(&buf, pfx, "attn.indexer.k_norm.weight"), ihd);
        }
        if (ix) {
            try p.mxfp8(try at(&buf, pfx, "attn.indexer.wq_b"), &.{ih * ihd}, ql);
            try p.dense(try at(&buf, pfx, "attn.indexer.weights_proj.weight"), &.{ ih, D }, 0.09, 0, true);
        }
        try p.dense(try at(&buf, pfx, "ffn.gate.weight"), &.{ E, D }, 0.09, 0, true);
        // Pin three consecutive experts per layer so every token mixes even (hot) and odd (cold) banks.
        const v = try a.alloc(f32, E);
        for (v, 0..) |*b, e| b.* = if ((e + E - (3 * li) % E) % E < 3) 100 else 0;
        try p.put(try at(&buf, pfx, "ffn.gate.bias"), "F32", &.{E}, std.mem.sliceAsBytes(v));
        try p.mxfp8(try at(&buf, pfx, "ffn.shared_experts.w1"), &.{INTER}, D);
        try p.mxfp8(try at(&buf, pfx, "ffn.shared_experts.w3"), &.{INTER}, D);
        try p.mxfp8(try at(&buf, pfx, "ffn.shared_experts.w2"), &.{D}, INTER);
        try x.put(&p, li);
    }
    return p.bytes();
}

fn coldPack(a: std.mem.Allocator, l: usize, x: ?*const Experts) ![]u8 {
    const names = [_][]const u8{ "w1", "w3", "w2" };
    var p = fixture.Pack.init(a, 0);
    for (names, 0..) |n, pi| {
        const out: u64 = if (pi == 2) D else INTER;
        const in: u64 = if (pi == 2) INTER else D;
        const row_bytes = in / 32 * 17;
        var data: std.ArrayList(u8) = .empty;
        var rows: u64 = 0;
        for (0..E) |e| if (e % 2 == 1) {
            if (x) |xx| try data.appendSlice(a, try xx.ggmlMxfp4(a, l, pi, e)) else try data.appendNTimes(a, 0, out * row_bytes);
            rows += 1;
        };
        var buf: [96]u8 = undefined;
        try p.put(try std.fmt.bufPrint(&buf, "layers.{d}.ffn.cold1.{s}.weight", .{ l, n }), "U8", &.{ rows, out, row_bytes }, data.items);
    }
    return p.bytes();
}

fn writeCold(a: std.mem.Allocator, dir: std.Io.Dir, x: *const Experts) !void {
    const io = testing.io;
    try dir.createDir(io, "hybrid", .default_dir);
    for (0..RATIOS.len) |l| {
        var pb: [64]u8 = undefined;
        try dir.writeFile(io, .{ .sub_path = try std.fmt.bufPrint(&pb, "hybrid/cold-L{d:0>2}.safetensors", .{l}), .data = try coldPack(a, l, x) });
    }
}

fn manifestJson(a: std.mem.Allocator, mode: enum { reversed_hot, two_banks }) ![]u8 {
    var s: std.ArrayList(u8) = .empty;
    try s.print(a, "{{\"format\":\"twig-hybrid-overlay\",\"version\":1,\"n_layers\":{d},\"n_experts\":{d},\"hidden\":{d},\"inter\":{d},\"layer\":[", .{ RATIOS.len, E, D, INTER });
    for (0..RATIOS.len) |l| {
        if (l > 0) try s.append(a, ',');
        try s.appendSlice(a, "{\"banks\":[{\"kind\":\"hot\",\"encoding\":\"mxfp4\",\"experts\":[");
        switch (mode) {
            .reversed_hot => {
                for (0..E) |i| {
                    const e = E - 1 - i;
                    try s.print(a, "{s}{d}", .{ if (i == 0) "" else ",", e });
                }
            },
            .two_banks => {
                var first = true;
                for (0..E) |e| if (e % 2 == 0) {
                    try s.print(a, "{s}{d}", .{ if (first) "" else ",", e });
                    first = false;
                };
            },
        }
        try s.appendSlice(a, "]}");
        if (mode == .two_banks) {
            try s.appendSlice(a, ",{\"kind\":\"cold\",\"encoding\":\"ggml\",\"types\":{\"w1\":\"MXFP4\",\"w3\":\"MXFP4\",\"w2\":\"MXFP4\"},\"experts\":[");
            var first = true;
            var n: usize = 0;
            for (0..E) |e| if (e % 2 == 1) {
                try s.print(a, "{s}{d}", .{ if (first) "" else ",", e });
                first = false;
                n += 1;
            };
            try s.appendSlice(a, "],\"expert_sha256\":[");
            for (0..n) |i| try s.appendSlice(a, if (i == 0) "\"\"" else ",\"\"");
            try s.appendSlice(a, "]}");
        }
        try s.appendSlice(a, "]}");
    }
    try s.appendSlice(a, "]");
    if (mode == .two_banks) {
        try s.appendSlice(a, ",\"files\":{");
        for (0..RATIOS.len) |l| {
            const sz = (try coldPack(a, l, null)).len;
            try s.print(a, "{s}\"hybrid/cold-L{d:0>2}.safetensors\":{{\"bytes\":{d},\"sha256\":\"\"}}", .{ if (l == 0) "" else ",", l, sz });
        }
        try s.appendSlice(a, "}");
    }
    try s.appendSlice(a, "}");
    return s.items;
}

fn parseManifest(raw: []const u8) !hybrid.Manifest {
    var why: []const u8 = "";
    return hybrid.parseManifest(testing.allocator, raw, .{ .n_layers = RATIOS.len, .n_experts = E, .hidden = D, .inter = INTER }, &why);
}

const Module = struct {
    cfg: @import("config.zig").Config,
    w: model.Weights,
    s: mlx.mlx_stream,
    m: *dsv41.Dsv41Model,

    fn open(dir: []const u8, plan: ?*const hybrid.Manifest) !*Module {
        mlx.installErrorHandler();
        const gpa = testing.allocator;
        const r = try gpa.create(Module);
        errdefer gpa.destroy(r);
        r.cfg = try @import("../../sdk/testing/pack_config.zig").packConfig(@import("config.zig"), testing.io, dir);
        r.w = try dsv41.loadPack(testing.io, gpa, dir, false);
        errdefer r.w.deinit();
        r.s = mlx.gpuStream();
        errdefer _ = mlx.mlx_stream_free(r.s);
        r.m = try dsv41.init(gpa, &r.cfg, &r.w, r.s, .{ .act = .bfloat16, .pack_dir = dir, .hybrid = plan });
        return r;
    }

    fn close(r: *Module) void {
        r.m.deinit();
        _ = mlx.mlx_stream_free(r.s);
        r.w.deinit();
        testing.allocator.destroy(r);
    }

    fn logits(r: *Module, a: std.mem.Allocator, ids: []const u32, calls: []const u32, ab_dir: ?mlx.mlx_array) ![]f32 {
        const gpa = testing.allocator;
        var st = try dsv41.initState(r.m, gpa);
        defer st.deinit();
        if (ab_dir) |d| {
            try ablation.stateArm(&st, .{ .directions = .{ .ctx = d.ctx }, .row = 0, .strength = 0.5, .key = 7 }, D, r.s);
        }
        const out = try a.alloc(f32, calls.len * VOCAB);
        var at: usize = 0;
        for (calls, 0..) |n, i| {
            const l = try dsv41.extend(r.m, gpa, &st, ids[at..][0..n], .last);
            defer _ = mlx.mlx_array_free(l);
            var f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f);
            try mlx.check(mlx.mlx_astype(&f, l, .float32, r.s));
            try mlx.check(mlx.mlx_array_eval(f));
            @memcpy(out[i * VOCAB ..][0..VOCAB], (mlx.mlx_array_data_float32(f) orelse return error.NoData)[0..VOCAB]);
            at += n;
        }
        return out;
    }
};

fn topOf(row: []const f32) u32 {
    var best: usize = 0;
    for (row, 0..) |v, i| if (v > row[best]) {
        best = i;
    };
    return @intCast(best);
}

fn maxRelDiff(x: []const f32, y: []const f32) f32 {
    var num: f32 = 0;
    var den: f32 = 0;
    for (x, y) |p, q| {
        num = @max(num, @abs(p - q));
        den = @max(den, @abs(q));
    }
    return num / @max(den, 1e-30);
}

fn minCos(x: []const f32, y: []const f32, stride: usize) f64 {
    var worst: f64 = 1.0;
    for (0..x.len / stride) |r| {
        const a = x[r * stride ..][0..stride];
        const b = y[r * stride ..][0..stride];
        var dot: f64 = 0;
        var aa: f64 = 0;
        var bb: f64 = 0;
        for (a, b) |p, q| {
            dot += @as(f64, p) * q;
            aa += @as(f64, p) * p;
            bb += @as(f64, q) * q;
        }
        worst = @min(worst, dot / @sqrt(@max(aa * bb, 1e-30)));
    }
    return worst;
}

test "dsv41 hybrid pack region L=9..16: mixed hot+cold (!all_hot_resident) matches full weights, compiled, tail, and ablated" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ex = try Experts.init(a, 107);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try configJson(a) });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try trunkWeights(a, 53, &ex) });
    try writeCold(a, tmp.dir, &ex);
    var dir_buf: [512]u8 = undefined;
    const dir = try a.dupe(u8, dir_buf[0..try tmp.dir.realPath(io, &dir_buf)]);

    var rev_plan = try parseManifest(try manifestJson(a, .reversed_hot));
    defer rev_plan.deinit();
    var mix_plan = try parseManifest(try manifestJson(a, .two_banks));
    defer mix_plan.deinit();

    const full = try Module.open(dir, null);
    defer full.close();
    const rev = try Module.open(dir, &rev_plan);
    defer rev.close();
    const mixed = try Module.open(dir, &mix_plan);
    defer mixed.close();

    // Both hybrid models take the non-resident path (`!all_hot_resident`) with empty `ly.experts`.
    for ([_]*Module{ rev, mixed }) |mod| {
        const hy = mod.m.hybrid.?;
        try testing.expect(!hy.all_hot_resident);
        for (mod.m.layers[0..mod.m.n_layers]) |ly| {
            try testing.expect(ly.experts.gate.w.ctx == null);
            try testing.expect(ly.experts.gu == null);
        }
    }

    // 35 deterministic tokens: exercises cold prompts of L=9, 15, 16 and a 20+15 prefix-cache tail.
    const ids = [_]u32{
        3,  17, 42, 9,  7,  25, 1,  60, 11, 2,  90, 33, 5,  71, 18, 44, 6,  29,
        50, 12, 81, 4,  19, 63, 27, 8,  55, 14, 72, 31, 9,  66, 22, 38, 15,
    };
    const cases = [_][]const u32{
        &.{9},
        &.{15},
        &.{16},
        &.{ 16, 15 },
        &.{ 20, 15 },
    };

    for (cases) |calls| {
        var all_region_width = true;
        for (calls) |n| if (n > 16) {
            all_region_width = false;
        };

        // Compiled `RegionBody(.ffn)` path (`L = 9..16` and `20+15` prefix-cache tail).
        const want = try full.logits(a, &ids, calls, null);
        const got_rev = try rev.logits(a, &ids, calls, null);
        const diff_rev = maxRelDiff(got_rev, want);
        const got_mix = try mixed.logits(a, &ids, calls, null);
        const diff_compiled = maxRelDiff(got_mix, want);

        // Wide `moe()` path (`regions` cleared) on the same sequences.
        const full_saved = full.m.regions;
        const rev_saved = rev.m.regions;
        const mix_saved = mixed.m.regions;
        full.m.regions = full_saved[0..0];
        rev.m.regions = rev_saved[0..0];
        mixed.m.regions = mix_saved[0..0];
        defer {
            full.m.regions = full_saved;
            rev.m.regions = rev_saved;
            mixed.m.regions = mix_saved;
        }
        const want_wide = try full.logits(a, &ids, calls, null);
        const got_rev_wide = try rev.logits(a, &ids, calls, null);
        const got_mix_wide = try mixed.logits(a, &ids, calls, null);
        full.m.regions = full_saved;
        rev.m.regions = rev_saved;
        mixed.m.regions = mix_saved;

        const diff_rev_wide = maxRelDiff(got_rev_wide, want_wide);
        const diff_wide = maxRelDiff(got_mix_wide, want_wide);
        const cos_mix = minCos(got_mix, want, VOCAB);
        const cos_wide = minCos(got_mix_wide, want_wide, VOCAB);
        std.debug.print("hybrid_region calls={any}: rev={e:.2}/{e:.2} mix={e:.2}/{e:.2} cos={d:.5}/{d:.5}\n", .{ calls, diff_rev, diff_rev_wide, diff_compiled, diff_wide, cos_mix, cos_wide });

        if (all_region_width) {
            try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got_rev)));
            try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want_wide)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(got_rev_wide)));
            try testing.expect(diff_compiled < 3e-2);
            try testing.expect(diff_wide < 3e-2);
            for (0..calls.len) |ci| {
                try testing.expectEqual(topOf(want[ci * VOCAB ..][0..VOCAB]), topOf(got_mix[ci * VOCAB ..][0..VOCAB]));
                try testing.expectEqual(topOf(want_wide[ci * VOCAB ..][0..VOCAB]), topOf(got_mix_wide[ci * VOCAB ..][0..VOCAB]));
            }
        } else {
            // `calls[0] = 20 > region_rows` crosses wide `hybridSlotPrefill` (`cold_f16`) vs `moePrefill` before the `L=15` tail.
            try testing.expect(diff_rev < 1e-1 and minCos(got_rev, want, VOCAB) > 0.995);
            try testing.expect(diff_rev_wide < 1e-1 and minCos(got_rev_wide, want_wide, VOCAB) > 0.995);
            try testing.expect(diff_compiled < 1e-1 and cos_mix > 0.995);
            try testing.expect(diff_wide < 1e-1 and cos_wide > 0.995);
        }
    }

    // Ablated `ffnStretch` at L=15 on `!all_hot_resident` packs (compiled and wide).
    var ab_vals: [D]f32 = undefined;
    for (&ab_vals, 0..) |*v, i| v.* = if (i % 2 == 0) 1.0 / @sqrt(@as(f32, D)) else -1.0 / @sqrt(@as(f32, D));
    const ab_dir = mlx.mlx_array_new_data(&ab_vals, &[_]c_int{ 1, D }, 2, .float32);
    defer _ = mlx.mlx_array_free(ab_dir);

    const ab_calls = [_]u32{15};
    const want_ab = try full.logits(a, &ids, &ab_calls, ab_dir);
    const rev_ab = try rev.logits(a, &ids, &ab_calls, ab_dir);
    try testing.expectEqualSlices(u32, std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(want_ab)), std.mem.bytesAsSlice(u32, std.mem.sliceAsBytes(rev_ab)));

    const mix_ab = try mixed.logits(a, &ids, &ab_calls, ab_dir);
    const diff_ab = maxRelDiff(mix_ab, want_ab);
    try testing.expect(diff_ab < 3e-2);
    try testing.expectEqual(topOf(want_ab), topOf(mix_ab));

    const full_ab_saved = full.m.regions;
    const mix_ab_saved = mixed.m.regions;
    full.m.regions = full_ab_saved[0..0];
    mixed.m.regions = mix_ab_saved[0..0];
    defer {
        full.m.regions = full_ab_saved;
        mixed.m.regions = mix_ab_saved;
    }
    const want_ab_wide = try full.logits(a, &ids, &ab_calls, ab_dir);
    const mix_ab_wide = try mixed.logits(a, &ids, &ab_calls, ab_dir);
    full.m.regions = full_ab_saved;
    mixed.m.regions = mix_ab_saved;
    const diff_ab_wide = maxRelDiff(mix_ab_wide, want_ab_wide);
    try testing.expect(diff_ab_wide < 3e-2);
    try testing.expectEqual(topOf(want_ab_wide), topOf(mix_ab_wide));
    std.debug.print("hybrid_region ablated L=15: compiled maxRelDiff={e:.2} wide maxRelDiff={e:.2} (0 greedy diffs)\n", .{ diff_ab, diff_ab_wide });
    try testing.expect(!mlx.errorPending());
}

test "dsv41 hybrid pack teardown: Dsv41Model.deinit frees Hybrid once and skips unevaluated cold_stats off the GPU stream thread" {
    if (mlx.noGpuBackend() or mlx.virtualGpu() or !mlx.metalKernelsAvailable()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const ex = try Experts.init(a, 131);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try configJson(a) });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = try trunkWeights(a, 71, &ex) });
    try writeCold(a, tmp.dir, &ex);
    var dir_buf: [512]u8 = undefined;
    const dir = try a.dupe(u8, dir_buf[0..try tmp.dir.realPath(io, &dir_buf)]);

    var mix_plan = try parseManifest(try manifestJson(a, .two_banks));
    defer mix_plan.deinit();

    const mixed = try Module.open(dir, &mix_plan);
    const hy = mixed.m.hybrid.?;

    // Plant an unevaluated GPU array in `cold_stats[0]` (as an unexecuted tail layer can leave behind),
    // then run `m.deinit()` on a fresh OS thread that has no `Stream(gpu, 0)` encoder.
    const z0 = mlx.mlx_array_new_data(&[_]u32{ 0, 0 }, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(z0);
    const z1 = mlx.mlx_array_new_data(&[_]u32{ 1, 0 }, &[_]c_int{2}, 1, .uint32);
    defer _ = mlx.mlx_array_free(z1);
    var lazy = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_add(&lazy, z0, z1, mixed.s));
    hy.cold_stats[0] = lazy;

    const Th = struct {
        fn run(m: *dsv41.Dsv41Model) void {
            m.deinit();
        }
    };
    const th = try std.Thread.spawn(.{}, Th.run, .{mixed.m});
    th.join();

    _ = mlx.mlx_stream_free(mixed.s);
    mixed.w.deinit();
    testing.allocator.destroy(mixed);

    try testing.expect(!mlx.errorPending());
}
