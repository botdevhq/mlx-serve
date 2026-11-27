//! The hybrid pack's pure parts (`hybrid.zig`): manifest rules, the host split, device tables, safetensors headers,
//! a native expert's byte ranges and the use file. No MLX: these run anywhere `zig test` does.

const std = @import("std");
const testing = std.testing;
const H = @import("hybrid.zig");

const geo: H.Geometry = .{ .n_layers = 2, .n_experts = 8, .hidden = 512, .inter = 256 };
const real: H.Geometry = .{ .n_layers = 40, .n_experts = 384, .hidden = 5120, .inter = 2304 };

const cold_ggml =
    \\"encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ3_XXS"}
;
const cold_affine =
    \\"encoding":"affine","bits":{"w1":2,"w3":2,"w2":3},"group":{"w1":64,"w3":64,"w2":64}
;

const files_both =
    \\"files":{"hybrid/cold-L00.safetensors":{"bytes":4096,"sha256":""},"hybrid/cold-L01.safetensors":{"bytes":4096,"sha256":""}}
;

fn manifest(a: std.mem.Allocator, layer1: []const u8) ![]u8 {
    return manifestWith(a, layer1, files_both);
}

fn manifestWith(a: std.mem.Allocator, layer1: []const u8, files: []const u8) ![]u8 {
    return std.fmt.allocPrint(a,
        \\{{"format":"twig-hybrid-overlay","version":1,"n_layers":2,"n_experts":8,"hidden":512,"inter":256,
        \\ "layer":[
        \\  {{"banks":[{{"kind":"hot","encoding":"mxfp4","experts":[0,2,4,6]}},
        \\            {{"kind":"cold",{s},"experts":[1,3,5,7],"expert_sha256":["a","b","c","d"]}}]}},
        \\  {s}
        \\ ]{s}{s}}}
    , .{ cold_ggml, layer1, if (files.len > 0) "," else "", files });
}

const layer1_ok =
    \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[7,0]},
    \\          {"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[1,2,3],"expert_sha256":["","",""]},
    \\          {"kind":"cold","encoding":"affine","bits":{"w1":2,"w3":2,"w2":3},"group":{"w1":64,"w3":64,"w2":64},"experts":[6,5,4],"expert_sha256":["","",""]}]}
;

fn expectRefused(layer1: []const u8, want: H.Error) !void {
    const raw = try manifest(testing.allocator, layer1);
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    try testing.expectError(want, H.parseManifest(testing.allocator, raw, geo, &why));
    try testing.expect(why.len > 0);
}

test "hybrid manifest: banks, slot table and sizes" {
    const raw = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    try testing.expectEqual(@as(u64, 6), m.hotCount());
    try testing.expectEqual(@as(u32, 3), m.maxBanks());
    const l1 = &m.layers[1];
    try testing.expectEqual(@as(u32, 0), l1.bankOf(7));
    try testing.expectEqual(@as(u32, 0), l1.rowOf(7));
    try testing.expectEqual(@as(u32, 1), l1.rowOf(0));
    try testing.expectEqual(@as(u32, 2), l1.bankOf(4));
    try testing.expectEqual(@as(u32, 2), l1.rowOf(4));
    try testing.expectEqual(@as(u32, 1), l1.bankOf(3));
    try testing.expect(l1.banks[2].?.enc == .affine);
    try testing.expectEqual(H.GgmlType.iq3_xxs, m.layers[0].banks[1].?.enc.ggml[2]);
    const sz = m.residentBytes();
    try testing.expectEqual(6 * H.expertBytes(.mxfp4, geo), sz.hot);
}

test "hybrid manifest: refusals" {
    // an expert in two banks / in none
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[3,4,5,6],"expert_sha256":["","","",""]}]}
    , error.HybridPartition);
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[4,5,6],"expert_sha256":["","",""]}]}
    , error.HybridPartition);
    // gate and up differ; a type outside the list; affine bits 5
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_S","w2":"IQ2_XXS"},"experts":[4,5,6,7],"expert_sha256":["","","",""]}]}
    , error.HybridEncoding);
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"ggml","types":{"w1":"Q3_K","w3":"Q3_K","w2":"IQ2_XXS"},"experts":[4,5,6,7],"expert_sha256":["","","",""]}]}
    , error.HybridEncoding);
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"affine","bits":{"w1":2,"w3":2,"w2":5},"group":{"w1":64,"w3":64,"w2":64},"experts":[4,5,6,7],"expert_sha256":["","","",""]}]}
    , error.HybridEncoding);
    // two cold banks of one encoding; an empty cold bank; a reserved field; bank 0 cold
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[2,3,4],"expert_sha256":["","",""]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[5,6,7],"expert_sha256":["","",""]}]}
    , error.HybridEncoding);
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3,4,5,6,7]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[],"expert_sha256":[]}]}
    , error.HybridBanks);
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3,4,5,6,7],"free_rows":2}]}
    , error.HybridReserved);
    try expectRefused(
        \\{"banks":[{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[0,1,2,3,4,5,6,7],"expert_sha256":["","","","","","","",""]}]}
    , error.HybridBanks);
    // the hash list must match the rows
    try expectRefused(
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[4,5,6,7],"expert_sha256":[""]}]}
    , error.HybridBanks);
    // wrong geometry
    var why: []const u8 = "";
    const raw = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(raw);
    try testing.expectError(error.HybridGeometry, H.parseManifest(testing.allocator, raw, .{ .n_layers = 2, .n_experts = 8, .hidden = 512, .inter = 512 }, &why));
    try testing.expectError(error.HybridJson, H.parseManifest(testing.allocator, "{", geo, &why));
}

test "hybrid manifest: an all-native layer and an all-cold layer" {
    const raw = try manifest(testing.allocator,
        \\{"banks":[{"kind":"hot","encoding":"mxfp4","experts":[]},{"kind":"cold","encoding":"ggml","types":{"w1":"IQ2_XXS","w3":"IQ2_XXS","w2":"IQ2_XXS"},"experts":[0,1,2,3,4,5,6,7],"expert_sha256":["","","","","","","",""]}]}
    );
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    try testing.expectEqual(@as(usize, 0), m.layers[1].banks[0].?.experts.len);
    for (0..8) |e| try testing.expectEqual(@as(u32, 1), m.layers[1].bankOf(e));
}

test "hybrid split: host kinds and rows, device tables" {
    const raw = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    const ids = [_]u32{ 7, 4, 3, 0, 6, 1 };
    var kind: [6]u8 = undefined;
    var row: [6]u32 = undefined;
    try H.splitHost(&m.layers[1], &ids, &kind, &row);
    try testing.expectEqualSlices(u8, &.{ 0, 2, 1, 0, 2, 1 }, &kind);
    try testing.expectEqualSlices(u32, &.{ 0, 2, 2, 1, 0, 0 }, &row);
    try testing.expectError(error.HybridRoute, H.splitHost(&m.layers[1], &.{9}, kind[0..1], row[0..1]));
    var bank_of: [8]u32 = undefined;
    var rows: [3][8]u32 = undefined;
    var row_of: [3][]u32 = .{ &rows[0], &rows[1], &rows[2] };
    H.deviceTables(&m.layers[1], &bank_of, &row_of);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 1, 1, 2, 2, 2, 0 }, &bank_of);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 0, 0, 0, 0, 0, 0 }, &rows[0]);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 1, 2, 0, 0, 0, 0 }, &rows[1]);
    try testing.expectEqualSlices(u32, &.{ 0, 0, 0, 0, 2, 1, 0, 0 }, &rows[2]);
}

test "hybrid bytes per expert match FORMAT.md" {
    try testing.expectEqual(@as(u64, 18_800_640), H.expertBytes(.mxfp4, real));
    try testing.expectEqual(@as(u64, 9_123_840), H.expertBytes(.{ .ggml = .{ .iq2_xxs, .iq2_xxs, .iq2_xxs } }, real));
    try testing.expectEqual(@as(u64, 10_598_400), H.expertBytes(.{ .ggml = .{ .iq2_xxs, .iq2_xxs, .iq3_xxs } }, real));
    try testing.expectEqual(@as(u64, 11_059_200), H.expertBytes(.{ .affine = .{ .bits = .{ 2, 2, 2 }, .group = .{ 64, 64, 64 } } }, real));
    try testing.expectEqual(@as(u64, 12_533_760), H.expertBytes(.{ .affine = .{ .bits = .{ 2, 2, 3 }, .group = .{ 64, 64, 64 } } }, real));
    var buf: [3]H.TensorSpec = undefined;
    const t = H.tensorSpecs(.{ .ggml = .{ .iq2_xxs, .iq2_xxs, .iq3_xxs } }, real, 2, &buf);
    try testing.expectEqual(@as(usize, 1), t.len);
    try testing.expectEqual(@as(u64, 5120), t[0].out);
    try testing.expectEqual(@as(u64, 882), t[0].cols);
}

fn header(a: std.mem.Allocator, json: []const u8, data_len: usize) ![]u8 {
    const out = try a.alloc(u8, 8 + json.len + data_len);
    std.mem.writeInt(u64, out[0..8], json.len, .little);
    @memcpy(out[8..][0..json.len], json);
    @memset(out[8 + json.len ..], 0);
    return out;
}

test "hybrid safetensors header and a native expert's ranges" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // geo: gate [256, 512] -> weight U32 [8, 256, 64] (65,536 B an expert), scales U8 [8, 256, 16] (4,096 B)
    const json =
        \\{"__metadata__":{"format":"mlx"},
        \\ "language_model.layers.1.ffn.experts.w1.weight":{"dtype":"U32","shape":[8,256,64],"data_offsets":[0,524288]},
        \\ "language_model.layers.1.ffn.experts.w1.scales":{"dtype":"U8","shape":[8,256,16],"data_offsets":[524288,557056]}}
    ;
    const file = try header(a, json, 557056);
    const ts = try H.parseHeader(a, file[0 .. 8 + json.len], file.len);
    try testing.expectEqual(@as(usize, 2), ts.len);
    var nb: [128]u8 = undefined;
    const w = H.findTensor(ts, try H.baseName(&nb, 1, 0, false)).?;
    const r = try H.hotRange(w, geo, 0, .weight, 3);
    try testing.expectEqual(@as(u64, 8 + json.len + 3 * 65536), r.offset);
    try testing.expectEqual(@as(u64, 65536), r.len);
    const s = H.findTensor(ts, try H.baseName(&nb, 1, 0, true)).?;
    const rs = try H.hotRange(s, geo, 0, .scales, 7);
    try testing.expectEqual(@as(u64, 8 + json.len + 524288 + 7 * 4096), rs.offset);
    // a scales tensor in the weight's place, an expert past the end, a down-shaped tensor for the gate
    try testing.expectError(error.HybridBase, H.hotRange(s, geo, 0, .weight, 0));
    try testing.expectError(error.HybridBase, H.hotRange(w, geo, 0, .weight, 8));
    try testing.expectError(error.HybridBase, H.hotRange(w, geo, 2, .weight, 0));
    // offsets past the file, size mismatch, a truncated prefix
    try testing.expectError(error.HybridSafetensors, H.parseHeader(a, file[0 .. 8 + json.len], file.len - 1));
    const bad =
        \\{"x":{"dtype":"U32","shape":[2,2],"data_offsets":[0,15]}}
    ;
    const f2 = try header(a, bad, 15);
    try testing.expectError(error.HybridSafetensors, H.parseHeader(a, f2[0 .. 8 + bad.len], f2.len));
    try testing.expectError(error.HybridSafetensors, H.parseHeader(a, file[0..20], file.len));
}

test "hybrid use file: counts by bank, encode and load" {
    const raw = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    var u = try H.Usage.init(testing.allocator, 2, 8);
    defer u.deinit(testing.allocator);
    u.note(&m.layers[1], 1, &.{ 7, 4, 4, 1 });
    var per = [_]u32{ 0, 0, 0, 0, 0, 0, 5, 2 };
    u.addCounts(&m.layers[1], 1, &per);
    try testing.expectEqual(@as(u64, 3), u.counts[8 + 7]);
    try testing.expectEqual(@as(u64, 2), u.counts[8 + 4]);
    try testing.expectEqual(@as(u64, 5), u.counts[8 + 6]);
    const cold = u.counts.len / 2;
    try testing.expectEqual(@as(u64, 0), u.counts[cold + 8 + 7]); // expert 7 is hot in layer 1
    try testing.expectEqual(@as(u64, 2), u.counts[cold + 8 + 4]);
    try testing.expectEqual(@as(u64, 1), u.counts[cold + 8 + 1]);
    const buf = try testing.allocator.alloc(u8, u.fileBytes());
    defer testing.allocator.free(buf);
    u.encode(buf);
    var v = try H.Usage.init(testing.allocator, 2, 8);
    defer v.deinit(testing.allocator);
    try testing.expect(v.load(buf));
    try testing.expect(v.load(buf));
    try testing.expectEqual(@as(u64, 6), v.counts[8 + 7]);
    var w = try H.Usage.init(testing.allocator, 3, 8);
    defer w.deinit(testing.allocator);
    try testing.expect(!w.load(buf));
}

test "hybrid manifest: every cold layer's file size comes from files" {
    var why: []const u8 = "";
    {
        const raw = try manifest(testing.allocator, layer1_ok);
        defer testing.allocator.free(raw);
        var m = try H.parseManifest(testing.allocator, raw, geo, &why);
        defer m.deinit();
        try testing.expectEqual(@as(u64, 4096), m.layers[0].cold_file_bytes);
        try testing.expectEqual(@as(u64, 4096), m.layers[1].cold_file_bytes);
    }
    for ([_][]const u8{ "", "\"files\":{\"hybrid/cold-L00.safetensors\":{\"bytes\":4096}}", "\"files\":{\"hybrid/cold-L00.safetensors\":{\"bytes\":4096},\"hybrid/cold-L01.safetensors\":{\"bytes\":0}}" }) |files| {
        const raw = try manifestWith(testing.allocator, layer1_ok, files);
        defer testing.allocator.free(raw);
        try testing.expectError(error.HybridFormat, H.parseManifest(testing.allocator, raw, geo, &why));
    }
}

test "hybrid cold file header: exactly the tensors of the layer's cold banks, of their dtypes and shapes" {
    const raw = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    // layer 0: one ggml bank of 4 rows, IQ2_XXS gate/up [256, 512] (2 blocks of 66 B a row), IQ3_XXS down [512, 256]
    // (1 block of 98 B)
    const ok = [_]H.StTensor{
        .{ .name = "layers.0.ffn.cold1.w1.weight", .dtype = "U8", .shape = &.{ 4, 256, 132 }, .start = 0, .end = 0 },
        .{ .name = "layers.0.ffn.cold1.w3.weight", .dtype = "U8", .shape = &.{ 4, 256, 132 }, .start = 0, .end = 0 },
        .{ .name = "layers.0.ffn.cold1.w2.weight", .dtype = "U8", .shape = &.{ 4, 512, 98 }, .start = 0, .end = 0 },
    };
    var nb: [128]u8 = undefined;
    try H.checkColdHeader(&ok, &m.layers[0], geo, 0, &why, &nb);
    // a foreign tensor riding along (it would land in the weights map the DSpark stages read)
    const extra = ok ++ [_]H.StTensor{.{ .name = "mtp.0.norm.weight", .dtype = "BF16", .shape = &.{512}, .start = 0, .end = 0 }};
    try testing.expectError(error.HybridColdFile, H.checkColdHeader(&extra, &m.layers[0], geo, 0, &why, &nb));
    // a wrong shape, a wrong dtype, a missing tensor, the other layer's names
    var bad = ok;
    bad[2].shape = &.{ 4, 1, 98 };
    try testing.expectError(error.HybridColdFile, H.checkColdHeader(&bad, &m.layers[0], geo, 0, &why, &nb));
    try testing.expectEqualStrings("layers.0.ffn.cold1.w2.weight", why);
    bad = ok;
    bad[0].dtype = "U32";
    try testing.expectError(error.HybridColdFile, H.checkColdHeader(&bad, &m.layers[0], geo, 0, &why, &nb));
    try testing.expectError(error.HybridColdFile, H.checkColdHeader(ok[0..2], &m.layers[0], geo, 0, &why, &nb));
    try testing.expectError(error.HybridColdFile, H.checkColdHeader(&ok, &m.layers[0], geo, 1, &why, &nb));
}

fn standalone(a: std.mem.Allocator, files: []const u8) ![]u8 {
    const raw = try manifestWith(a, layer1_ok, files);
    defer a.free(raw);
    return std.mem.replaceOwned(u8, a, raw, H.format_overlay, H.format_standalone);
}

test "hybrid manifest: a standalone pack (twig-hybrid-pack) names a hot file of every layer with a hot bank, sizes from files" {
    const ok = try standalone(testing.allocator,
        \\"files":{"hybrid/cold-L00.safetensors":{"bytes":4096,"sha256":""},"hybrid/cold-L01.safetensors":{"bytes":4097,"sha256":""},
        \\ "hybrid/hot-L00.safetensors":{"bytes":9000,"sha256":""},"hybrid/hot-L01.safetensors":{"bytes":9001,"sha256":""},
        \\ "config.json":{"bytes":10,"sha256":""}}
    );
    defer testing.allocator.free(ok);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, ok, geo, &why);
    defer m.deinit();
    try testing.expect(m.standalone);
    try testing.expectEqual(@as(u64, 9000), m.layers[0].hot_file_bytes);
    try testing.expectEqual(@as(u64, 9001), m.layers[1].hot_file_bytes);
    try testing.expectEqual(@as(u64, 4097), m.layers[1].cold_file_bytes);
    // the overlay manifest is not standalone and needs no hot file
    const ov = try manifest(testing.allocator, layer1_ok);
    defer testing.allocator.free(ov);
    var mo = try H.parseManifest(testing.allocator, ov, geo, &why);
    defer mo.deinit();
    try testing.expect(!mo.standalone);
    try testing.expectEqual(@as(u64, 0), mo.layers[0].hot_file_bytes);
    // a hot file missing from files, or with no size, is refused
    const missing = try standalone(testing.allocator,
        \\"files":{"hybrid/cold-L00.safetensors":{"bytes":4096,"sha256":""},"hybrid/cold-L01.safetensors":{"bytes":4097,"sha256":""},
        \\ "hybrid/hot-L00.safetensors":{"bytes":9000,"sha256":""}}
    );
    defer testing.allocator.free(missing);
    try testing.expectError(error.HybridFormat, H.parseManifest(testing.allocator, missing, geo, &why));
    try testing.expectEqualStrings("a hot file not in files", why);
    const nosize = try standalone(testing.allocator,
        \\"files":{"hybrid/cold-L00.safetensors":{"bytes":4096,"sha256":""},"hybrid/cold-L01.safetensors":{"bytes":4097,"sha256":""},
        \\ "hybrid/hot-L00.safetensors":{"bytes":9000,"sha256":""},"hybrid/hot-L01.safetensors":{"sha256":""}}
    );
    defer testing.allocator.free(nosize);
    try testing.expectError(error.HybridFormat, H.parseManifest(testing.allocator, nosize, geo, &why));
    // another format string is still refused
    const other = try testing.allocator.dupe(u8, ok);
    defer testing.allocator.free(other);
    other[std.mem.indexOf(u8, other, "twig").?] = 'x';
    try testing.expectError(error.HybridFormat, H.parseManifest(testing.allocator, other, geo, &why));
}

test "hybrid manifest: a standalone layer with an empty hot bank needs no hot file" {
    const raw = try std.fmt.allocPrint(testing.allocator,
        \\{{"format":"twig-hybrid-pack","version":1,"n_layers":2,"n_experts":8,"hidden":512,"inter":256,
        \\ "layer":[
        \\  {{"banks":[{{"kind":"hot","encoding":"mxfp4","experts":[]}},
        \\            {{"kind":"cold",{s},"experts":[0,1,2,3,4,5,6,7],"expert_sha256":["","","","","","","",""]}}]}},
        \\  {{"banks":[{{"kind":"hot","encoding":"mxfp4","experts":[0,1,2,3,4,5,6,7]}}]}}
        \\ ],"files":{{"hybrid/cold-L00.safetensors":{{"bytes":4096,"sha256":""}},"hybrid/hot-L01.safetensors":{{"bytes":100,"sha256":""}}}}}}
    , .{cold_ggml});
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    try testing.expectEqual(@as(u64, 0), m.layers[0].hot_file_bytes);
    try testing.expectEqual(@as(u64, 100), m.layers[1].hot_file_bytes);
    try testing.expectEqual(@as(u64, 0), m.layers[1].cold_file_bytes);
}

test "hybrid hot file header: exactly the hot bank's six tensors, [n_hot, out, cols], data to the file's end; rows by bank order" {
    const raw = try standalone(testing.allocator,
        \\"files":{"hybrid/cold-L00.safetensors":{"bytes":4096,"sha256":""},"hybrid/cold-L01.safetensors":{"bytes":4097,"sha256":""},
        \\ "hybrid/hot-L00.safetensors":{"bytes":9000,"sha256":""},"hybrid/hot-L01.safetensors":{"bytes":9001,"sha256":""}}
    );
    defer testing.allocator.free(raw);
    var why: []const u8 = "";
    var m = try H.parseManifest(testing.allocator, raw, geo, &why);
    defer m.deinit();
    // layer 0: 4 hot experts; gate/up [256, 512] -> weight [4, 256, 64] U32, scales [4, 256, 16] U8; down [512, 256]
    const n: u64 = 4;
    const sizes = [6]u64{ n * 256 * 64 * 4, n * 256 * 16, n * 256 * 64 * 4, n * 256 * 16, n * 512 * 32 * 4, n * 512 * 8 };
    const names = [6][]const u8{ "layers.0.ffn.hot.w1.weight", "layers.0.ffn.hot.w1.scales", "layers.0.ffn.hot.w3.weight", "layers.0.ffn.hot.w3.scales", "layers.0.ffn.hot.w2.weight", "layers.0.ffn.hot.w2.scales" };
    const shapes = [6][]const u64{ &.{ 4, 256, 64 }, &.{ 4, 256, 16 }, &.{ 4, 256, 64 }, &.{ 4, 256, 16 }, &.{ 4, 512, 32 }, &.{ 4, 512, 8 } };
    var ok: [6]H.StTensor = undefined;
    var at: u64 = 100;
    for (&ok, 0..) |*t, i| {
        t.* = .{ .name = names[i], .dtype = if (i % 2 == 0) "U32" else "U8", .shape = shapes[i], .start = at, .end = at + sizes[i] };
        at += sizes[i];
    }
    var nb: [128]u8 = undefined;
    try H.checkHotHeader(&ok, &m.layers[0], geo, 0, at, &why, &nb);
    var tb: [64]u8 = undefined;
    try testing.expectEqualStrings("layers.0.ffn.hot.w2.scales", try H.hotName(&tb, 0, 2, true));
    try testing.expectEqualStrings("hybrid/hot-L07.safetensors", try H.hotFileName(&tb, 7));
    // row r of the hot tensor is bank row r: the r-th slice
    const rg = try H.hotRangeIn(ok[4], geo, 2, .weight, n, 3);
    try testing.expectEqual(ok[4].start + 3 * 512 * 32 * 4, rg.offset);
    try testing.expectEqual(@as(u64, 512 * 32 * 4), rg.len);
    try testing.expectError(error.HybridBase, H.hotRangeIn(ok[4], geo, 2, .weight, n, 4));
    // trailing bytes, a foreign tensor, a wrong row count, a wrong dtype, a missing tensor, the other layer's names
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(&ok, &m.layers[0], geo, 0, at + 1, &why, &nb));
    const extra = ok ++ [_]H.StTensor{.{ .name = "layers.0.ffn.experts.w1.weight", .dtype = "U32", .shape = &.{ 8, 256, 64 }, .start = at, .end = at }};
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(&extra, &m.layers[0], geo, 0, at, &why, &nb));
    var bad = ok;
    bad[2].shape = &.{ 5, 256, 64 };
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(&bad, &m.layers[0], geo, 0, at, &why, &nb));
    try testing.expectEqualStrings("layers.0.ffn.hot.w3.weight", why);
    bad = ok;
    bad[1].dtype = "U32";
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(&bad, &m.layers[0], geo, 0, at, &why, &nb));
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(ok[0..5], &m.layers[0], geo, 0, at, &why, &nb));
    try testing.expectError(error.HybridHotFile, H.checkHotHeader(&ok, &m.layers[1], geo, 1, at, &why, &nb));
}
