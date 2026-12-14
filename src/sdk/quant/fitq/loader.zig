//! FITQ 1.0 container loader for `mlx-serve`.
//! Detects `model.fitq` in a model directory, computes exact resident RAM (excluding on-disk Engram tables),
//! and streams all tensors (`exact`, `int8row`, `plain8`, `packed`, `signs`, mixed-width MoE slabs) into
//! `Weights.map` via a single `F_NOCACHE` file descriptor.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const log = @import("../../util/log.zig");
const spec = @import("spec.zig");
const container = @import("container.zig");
const kernels = @import("kernels.zig");
const registry = @import("registry.zig");
const CodeType = spec.CodeType;
const FitqStream = container.FitqStream;
const TensorRecord = container.TensorRecord;

pub const LoadOptions = struct {
    vision: bool = false,
    /// Load `mtp.*` DSpark drafter weights (skipped when DSpark is off or `FITQ_SKIP_MTP` is set).
    load_mtp: bool = true,
    /// Quantize 2D F32 `mtp.*.ffn.experts.*` weights on-the-fly to native MXFP4 (group=32, 4-bit; 54 GB -> 7.1 GB!).
    quantize_mtp_experts_mxfp4: bool = true,
    /// Narrow remaining large 2D F32 MTP weights (attn/shared) to BF16 during load.
    narrow_large_mtp_f32: bool = true,
};

/// Returns the resolved `.fitq` file path if `model_dir` is a `.fitq` file or contains `model.fitq`. Caller frees.
pub fn fitqPath(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8) ?[]u8 {
    if (model_dir.len == 0) return null;
    if (std.mem.endsWith(u8, model_dir, ".fitq")) {
        std.Io.Dir.accessAbsolute(io, model_dir, .{}) catch return null;
        return allocator.dupe(u8, model_dir) catch null;
    }
    const candidate = std.fmt.allocPrint(allocator, "{s}/model.fitq", .{std.mem.trimEnd(u8, model_dir, "/")}) catch return null;
    std.Io.Dir.accessAbsolute(io, candidate, .{}) catch {
        allocator.free(candidate);
        return null;
    };
    return candidate;
}

pub fn isFitqDir(io: std.Io, model_dir: []const u8) bool {
    const p = fitqPath(std.heap.c_allocator, io, model_dir) orelse return false;
    std.heap.c_allocator.free(p);
    return true;
}

fn isVisionKey(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "vision.") or
        std.mem.startsWith(u8, name, "aligner.") or
        std.mem.startsWith(u8, name, "model.visual.") or
        std.mem.startsWith(u8, name, "visual.");
}

fn isOnDiskTable(rec: *const TensorRecord) bool {
    if ((rec.kind == .int8row or rec.kind == .packedrow) and std.mem.eql(u8, rec.role, "table")) return true;
    return std.mem.indexOf(u8, rec.name, ".engram.embed.") != null;
}

fn isMtpExpertF32(rec: *const TensorRecord) bool {
    if (rec.kind != .exact) return false;
    if (rec.dtype == null or !std.mem.eql(u8, rec.dtype.?, "F32")) return false;
    if (rec.shape.len != 2) return false;
    if (!std.mem.startsWith(u8, rec.name, "mtp.")) return false;
    if (std.mem.indexOf(u8, rec.name, ".ffn.experts.") == null) return false;
    return rec.shape[1] >= 32 and (rec.shape[1] % 32) == 0;
}

fn isLargeMtpF32(rec: *const TensorRecord) bool {
    if (rec.kind != .exact) return false;
    if (rec.dtype == null or !std.mem.eql(u8, rec.dtype.?, "F32")) return false;
    if (rec.shape.len != 2) return false;
    if (!std.mem.startsWith(u8, rec.name, "mtp.")) return false;
    return (rec.shape[0] * rec.shape[1]) >= (1024 * 1024);
}

/// Exact resident byte estimate for preflight memory budgeting (excludes on-disk Engram tables & optional vision/MTP).
pub fn residentBytes(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, load_vision: bool) !?u64 {
    return residentBytesOpt(allocator, io, model_dir, .{ .vision = load_vision });
}

pub fn residentBytesOpt(allocator: std.mem.Allocator, io: std.Io, model_dir: []const u8, opts: LoadOptions) !?u64 {
    const path = fitqPath(allocator, io, model_dir) orelse return null;
    defer allocator.free(path);
    var fs = try FitqStream.open(allocator, path);
    defer fs.deinit();

    const skip_mtp = !opts.load_mtp or std.c.getenv("FITQ_SKIP_MTP") != null;
    var total: u64 = 0;
    var it = fs.tensors.valueIterator();
    while (it.next()) |rec| {
        if (isOnDiskTable(rec)) continue;
        if (!opts.vision and isVisionKey(rec.name)) continue;
        if (skip_mtp and std.mem.startsWith(u8, rec.name, "mtp.")) continue;
        if (rec.kind == .int8row or rec.kind == .packedrow) {
            var elems: u64 = 1;
            for (rec.shape) |d| elems *= @as(u64, d);
            total += elems * 2;
            continue;
        }
        var nb: u64 = 0;
        var pit = rec.parts.valueIterator();
        while (pit.next()) |sp| nb += @as(u64, sp.nbytes);
        if (opts.quantize_mtp_experts_mxfp4 and isMtpExpertF32(rec)) {
            const elems: u64 = @as(u64, rec.shape[0]) * @as(u64, rec.shape[1]);
            nb = elems / 2 + elems / 32;
        } else if (opts.narrow_large_mtp_f32 and isLargeMtpF32(rec)) {
            nb /= 2;
        }
        total += nb;
    }
    return total;
}

fn exactMlxDtype(dtype_str: []const u8) !mlx.mlx_dtype {
    if (std.mem.eql(u8, dtype_str, "BF16")) return .bfloat16;
    if (std.mem.eql(u8, dtype_str, "F16")) return .float16;
    if (std.mem.eql(u8, dtype_str, "F32")) return .float32;
    if (std.mem.eql(u8, dtype_str, "I32")) return .int32;
    if (std.mem.eql(u8, dtype_str, "U32")) return .uint32;
    if (std.mem.eql(u8, dtype_str, "I8")) return .int8;
    if (std.mem.eql(u8, dtype_str, "U8")) return .uint8;
    return error.UnsupportedExactDtype;
}

fn shapeToCInt(shape: []const usize, out: *[8]c_int) ![]const c_int {
    if (shape.len > out.len) return error.BadShape;
    for (shape, 0..) |d, i| out[i] = @intCast(d);
    return out[0..shape.len];
}

fn scalesKeyAlloc(a: std.mem.Allocator, weight_key: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, weight_key, ".weight")) {
        return std.fmt.allocPrint(a, "{s}.scales", .{weight_key[0 .. weight_key.len - ".weight".len]});
    }
    return std.fmt.allocPrint(a, "{s}.scales", .{weight_key});
}

fn weightKeyAlloc(a: std.mem.Allocator, raw_name: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, raw_name, ".weight")) return a.dupe(u8, raw_name);
    return std.fmt.allocPrint(a, "{s}.weight", .{raw_name});
}

const MoeKey = struct {
    /// Target bank base key (without `.weight`/`.scales`), e.g. `layers.0.ffn.experts.gate_up` or `model.language_model.layers.0.mlp.experts.gate_proj`
    bank_base: []u8,
    expert_id: usize,
};

/// Parse a routed expert tensor name into `(bank_base, expert_id)`:
///   - DeepSeek: `layers.0.ffn.experts.17.gate_up` -> (`layers.0.ffn.experts.gate_up`, 17)
///   - DeepSeek: `layers.0.ffn.experts.17.down`    -> (`layers.0.ffn.experts.down_proj`, 17)
///   - GLM / HF: `model.language_model.layers.3.mlp.experts.5.gate_proj.weight` -> (`model.language_model.layers.3.mlp.experts.gate_proj`, 5)
fn parseMoeExpertName(a: std.mem.Allocator, name: []const u8) !?MoeKey {
    const needle = ".experts.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const prefix = name[0 .. pos + needle.len]; // includes ".experts."
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const eid_str = rest[0..dot];
    if (eid_str.len == 0) return null;
    const eid = std.fmt.parseInt(usize, eid_str, 10) catch return null;
    var proj = rest[dot + 1 ..];
    if (std.mem.endsWith(u8, proj, ".weight")) proj = proj[0 .. proj.len - ".weight".len];
    if (proj.len == 0) return null;
    // DeepSeek-V4.1 FITQ stores `.down`; mlx-serve `deepseek_v41` looks up `.down_proj`.
    const norm_proj = if (std.mem.eql(u8, proj, "down")) "down_proj" else proj;
    const base = try std.fmt.allocPrint(a, "{s}{s}", .{ prefix, norm_proj });
    return .{ .bank_base = base, .expert_id = eid };
}

fn putOwned(a: std.mem.Allocator, map: *std.StringHashMap(mlx.mlx_array), key: []const u8, arr: mlx.mlx_array) !void {
    const gop = try map.getOrPut(key);
    if (gop.found_existing) {
        _ = mlx.mlx_array_free(gop.value_ptr.*);
        gop.value_ptr.* = arr;
    } else {
        gop.key_ptr.* = try a.dupe(u8, key);
        gop.value_ptr.* = arr;
    }
}

/// Convert packed sign bits bytes (`len = n / 8`, LSB-first) into `u32[n / 32]` MLX array.
fn signBytesToMlxU32(a: std.mem.Allocator, raw: []const u8) !mlx.mlx_array {
    const nw = (raw.len + 3) / 4;
    const words = try a.alloc(u32, nw);
    defer a.free(words);
    @memset(words, 0);
    for (0..nw) |i| {
        var w: u32 = 0;
        for (0..4) |b| {
            const idx = i * 4 + b;
            if (idx < raw.len) w |= @as(u32, raw[idx]) << @intCast(b * 8);
        }
        words[i] = w;
    }
    const sh = [_]c_int{@intCast(nw)};
    return mlx.mlx_array_new_data(@ptrCast(words.ptr), &sh, 1, .uint32);
}

/// Stream-decode `int8row` `[R, D]` directly into a resident BF16 MLX array in bounded 4096-row chunks.
fn loadInt8RowAsBf16(a: std.mem.Allocator, fs: *const FitqStream, rec: *const TensorRecord) !mlx.mlx_array {
    if (rec.shape.len != 2) return error.BadShape;
    const R = rec.shape[0];
    const D = rec.shape[1];
    const u8_span = try fs.partFileSpan(rec, "u8");
    const sc_span = try fs.partFileSpan(rec, "scale");
    if (u8_span.nbytes != R * D or sc_span.nbytes != R * 2) return error.BadPartSize;

    const bf16_buf = try std.heap.c_allocator.alloc(u16, R * D);
    defer std.heap.c_allocator.free(bf16_buf);
    const sc_raw = try a.alloc(u8, sc_span.nbytes);
    defer a.free(sc_raw);
    try fs.preadRange(sc_span.offset, sc_raw);

    const chunk_rows: usize = 4096;
    const u8_chunk = try a.alloc(u8, @min(R, chunk_rows) * D);
    defer a.free(u8_chunk);

    var r0: usize = 0;
    while (r0 < R) {
        const nr = @min(chunk_rows, R - r0);
        const bytes_len = nr * D;
        try fs.preadRange(u8_span.offset + @as(u64, r0) * @as(u64, D), u8_chunk[0..bytes_len]);
        for (0..nr) |dr| {
            const r = r0 + dr;
            const sr = spec.f16ToF32(std.mem.readInt(u16, sc_raw[r * 2 ..][0..2], .little));
            const src_row = u8_chunk[dr * D .. (dr + 1) * D];
            const dst_row = bf16_buf[r * D .. (r + 1) * D];
            for (0..D) |c| {
                const q: f32 = @floatFromInt(@as(i32, src_row[c]) - 128);
                const fv: f32 = q * sr;
                const bits: u32 = @bitCast(fv);
                // Round-to-nearest-even F32 -> BF16
                const lsb = (bits >> 16) & 1;
                const rounded = bits +% (0x7FFF + lsb);
                dst_row[c] = @intCast(rounded >> 16);
            }
        }
        r0 += nr;
    }

    const sh = [_]c_int{ @intCast(R), @intCast(D) };
    return mlx.mlx_array_new_data(@ptrCast(bf16_buf.ptr), &sh, 2, .bfloat16);
}


fn loadPackedRowAsBf16(a: std.mem.Allocator, fs: *const FitqStream, rec: *const TensorRecord) !mlx.mlx_array {
    if (rec.shape.len != 2) return error.BadShape;
    const R = rec.shape[0];
    const D = rec.shape[1];
    const ct = rec.code orelse return error.MissingCode;
    const st_raw = try fs.preadPartAlloc(a, rec, "streams");
    defer a.free(st_raw);
    const sc_raw = try fs.preadPartAlloc(a, rec, "scale");
    defer a.free(sc_raw);
    const rw = ct.ringWords(D);
    const row_words = try a.alloc(u32, rw);
    defer a.free(row_words);
    const row_q = try a.alloc(u8, D);
    defer a.free(row_q);
    const bf16_buf = try std.heap.c_allocator.alloc(u16, R * D);
    defer std.heap.c_allocator.free(bf16_buf);
    const centre = ct.spec().centre();
    for (0..R) |r| {
        const sr = spec.f16ToF32(std.mem.readInt(u16, sc_raw[r * 2 ..][0..2], .little));
        const off = r * rw * 4;
        for (0..rw) |wi| row_words[wi] = std.mem.readInt(u32, st_raw[off + wi * 4 ..][0..4], .little);
        try spec.decodeRingCpu(row_words, D, ct, row_q);
        for (0..D) |c| {
            const fv: f32 = (@as(f32, @floatFromInt(row_q[c])) - centre) * sr * rec.unit;
            const bits: u32 = @bitCast(fv);
            const lsb = (bits >> 16) & 1;
            bf16_buf[r * D + c] = @intCast((bits +% (0x7FFF + lsb)) >> 16);
        }
    }
    const sh = [_]c_int{ @intCast(R), @intCast(D) };
    return mlx.mlx_array_new_data(@ptrCast(bf16_buf.ptr), &sh, 2, .bfloat16);
}

const ExpertSlot = struct {
    eid: usize,
    rec: *const TensorRecord,
};

fn tryNarrowExactF32ToBf16(allocator: std.mem.Allocator, raw: []const u8) !?[]u16 {
    if (raw.len < 4096 or (raw.len & 3) != 0) return null;
    const n = raw.len / 4;
    var i: usize = 0;
    while (i < n) : (i += 1) {
        const w = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        if ((w & 0xFFFF) != 0) return null;
    }
    const out = try allocator.alloc(u16, n);
    i = 0;
    while (i < n) : (i += 1) {
        const w = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
        out[i] = @intCast(w >> 16);
    }
    return out;
}

/// Loads all resident weights from `model_dir/model.fitq` into `map`.
/// Returns `false` if `model_dir` does not contain a FITQ container.
pub fn loadWeights(
    io: std.Io,
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    map: *std.StringHashMap(mlx.mlx_array),
    opts: LoadOptions,
) !bool {
    const path = fitqPath(allocator, io, model_dir) orelse return false;
    defer allocator.free(path);

    log.info("[fitq] loading container {s}\n", .{path});
    var fs = try FitqStream.open(allocator, path);
    defer fs.deinit();

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // Phase 1: Load all `signs` records into a temporary lookup table
    var sign_map = std.StringHashMap(mlx.mlx_array).init(allocator);
    defer {
        var sit = sign_map.valueIterator();
        while (sit.next()) |arr| _ = mlx.mlx_array_free(arr.*);
        sign_map.deinit();
    }
    {
        var it = fs.tensors.valueIterator();
        while (it.next()) |rec| {
            if (rec.kind != .signs) continue;
            const raw = try fs.preadPartAlloc(allocator, rec, "bits");
            defer allocator.free(raw);
            const arr = try signBytesToMlxU32(allocator, raw);
            try sign_map.put(rec.name, arr);
        }
    }

    // Phase 2: Group packed MoE routed expert tensors into per-(layer, proj) banks
    var moe_groups = std.StringHashMap(std.ArrayListUnmanaged(ExpertSlot)).init(allocator);
    defer {
        var mit = moe_groups.iterator();
        while (mit.next()) |me| {
            allocator.free(me.key_ptr.*);
            me.value_ptr.deinit(allocator);
        }
        moe_groups.deinit();
    }

    var n_exact: usize = 0;
    var n_f32_bf16: usize = 0;
    var n_mtp_mxfp4: usize = 0;
    var n_int8: usize = 0;
    var n_plain8: usize = 0;
    var n_packed_dense: usize = 0;
    var n_moe_banks: usize = 0;
    var n_skipped_tables: usize = 0;
    const skip_mtp = !opts.load_mtp or std.c.getenv("FITQ_SKIP_MTP") != null;

    // Phase 3: Load exact, int8row, plain8, dense packed; collect packed MoE experts
    {
        var it = fs.tensors.valueIterator();
        while (it.next()) |rec| {
            if (rec.kind == .signs) continue;
            if (isOnDiskTable(rec)) {
                n_skipped_tables += 1;
                continue;
            }
            if (!opts.vision and isVisionKey(rec.name)) continue;
            if (skip_mtp and std.mem.startsWith(u8, rec.name, "mtp.")) continue;

            switch (rec.kind) {
                .exact => {
                    const dt_str = rec.dtype orelse return error.MissingExactDtype;
                    const dt = try exactMlxDtype(dt_str);
                    var sh_buf: [8]c_int = undefined;
                    const sh = try shapeToCInt(rec.shape, &sh_buf);
                    const raw = try fs.preadPartAlloc(allocator, rec, "data");
                    defer allocator.free(raw);
                    if (opts.quantize_mtp_experts_mxfp4 and isMtpExpertF32(rec)) {
                        const arr = mlx.mlx_array_new_data(raw.ptr, sh.ptr, @intCast(sh.len), dt);
                        var bf = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(bf);
                        try mlx.check(mlx.mlx_astype(&bf, arr, .bfloat16, s));
                        _ = mlx.mlx_array_free(arr);
                        var qv = mlx.mlx_vector_array_new();
                        defer _ = mlx.mlx_vector_array_free(qv);
                        try mlx.check(mlx.mlx_quantize(&qv, bf, mlx.mlx_optional_int.some(32), mlx.mlx_optional_int.some(4), "mxfp4", .{ .ctx = null }, s));
                        _ = mlx.mlx_array_free(bf);
                        var qw = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(qw);
                        try mlx.check(mlx.mlx_vector_array_get(&qw, qv, 0));
                        var qs = mlx.mlx_array_new();
                        errdefer _ = mlx.mlx_array_free(qs);
                        try mlx.check(mlx.mlx_vector_array_get(&qs, qv, 1));
                        try mlx.check(mlx.mlx_array_eval(qw));
                        try mlx.check(mlx.mlx_array_eval(qs));
                        const wk = try weightKeyAlloc(allocator, rec.name);
                        defer allocator.free(wk);
                        const sk = try scalesKeyAlloc(allocator, wk);
                        defer allocator.free(sk);
                        try putOwned(allocator, map, wk, qw);
                        try putOwned(allocator, map, sk, qs);
                        n_mtp_mxfp4 += 1;
                        if ((n_mtp_mxfp4 & 15) == 0) _ = mlx.mlx_clear_cache();
                    } else {
                        var arr: mlx.mlx_array = .{ .ctx = null };
                        if (dt == .float32 and rec.shape.len == 2) {
                            if (try tryNarrowExactF32ToBf16(allocator, raw)) |bf_words| {
                                defer allocator.free(bf_words);
                                arr = mlx.mlx_array_new_data(@ptrCast(bf_words.ptr), sh.ptr, @intCast(sh.len), .bfloat16);
                                n_f32_bf16 += 1;
                            }
                        }
                        if (arr.ctx == null) {
                            arr = mlx.mlx_array_new_data(raw.ptr, sh.ptr, @intCast(sh.len), dt);
                            if (opts.narrow_large_mtp_f32 and isLargeMtpF32(rec)) {
                                var bf = mlx.mlx_array_new();
                                try mlx.check(mlx.mlx_astype(&bf, arr, .bfloat16, s));
                                try mlx.check(mlx.mlx_array_eval(bf));
                                _ = mlx.mlx_array_free(arr);
                                arr = bf;
                            }
                        }
                        try putOwned(allocator, map, rec.name, arr);
                        n_exact += 1;
                    }
                },
                .int8row => {
                    const arr = try loadInt8RowAsBf16(allocator, &fs, rec);
                    try putOwned(allocator, map, rec.name, arr);
                    n_int8 += 1;
                },
                .packedrow => {
                    const arr = try loadPackedRowAsBf16(allocator, &fs, rec);
                    try putOwned(allocator, map, rec.name, arr);
                    n_int8 += 1;
                },
                .plain8 => {
                    if (rec.shape.len != 2) return error.BadShape;
                    const N: c_int = @intCast(rec.shape[0]);
                    const K: c_int = @intCast(rec.shape[1]);
                    const u8_raw = try fs.preadPartAlloc(allocator, rec, "u8");
                    defer allocator.free(u8_raw);
                    const sr_raw = try fs.preadPartAlloc(allocator, rec, "s_row");
                    defer allocator.free(sr_raw);

                    const u8_arr = mlx.mlx_array_new_data(u8_raw.ptr, &[_]c_int{ N, K }, 2, .uint8);
                    defer _ = mlx.mlx_array_free(u8_arr);
                    const sr_arr = mlx.mlx_array_new_data(sr_raw.ptr, &[_]c_int{N}, 1, .float16);
                    defer _ = mlx.mlx_array_free(sr_arr);

                    var os_opt: ?mlx.mlx_array = null;
                    defer if (os_opt) |o| {
                        _ = mlx.mlx_array_free(o);
                    };
                    if (rec.rot_out > 1) {
                        const os_raw = try fs.preadPartAlloc(allocator, rec, "out_signs");
                        defer allocator.free(os_raw);
                        os_opt = try signBytesToMlxU32(allocator, os_raw);
                    }
                    const si_opt: ?mlx.mlx_array = if (rec.sign_in) |sn| sign_map.get(sn) else null;

                    const pair = try registry.registerPlain8(.{
                        .u8_w = u8_arr,
                        .s_row = sr_arr,
                        .sign_in = si_opt,
                        .out_signs = os_opt,
                        .N = N,
                        .K = K,
                        .rot_in = rec.rot_in,
                        .rot_out = rec.rot_out,
                    });
                    const wk = try weightKeyAlloc(allocator, rec.name);
                    defer allocator.free(wk);
                    const sk = try scalesKeyAlloc(allocator, wk);
                    defer allocator.free(sk);
                    try putOwned(allocator, map, wk, pair.w);
                    try putOwned(allocator, map, sk, pair.sc);
                    n_plain8 += 1;
                },
                .packed_mat => {
                    if (try parseMoeExpertName(allocator, rec.name)) |mk| {
                        const gop = try moe_groups.getOrPut(mk.bank_base);
                        if (gop.found_existing) {
                            allocator.free(mk.bank_base);
                        } else {
                            gop.value_ptr.* = .empty;
                        }
                        try gop.value_ptr.append(allocator, .{ .eid = mk.expert_id, .rec = rec });
                        continue;
                    }
                    if (rec.shape.len != 2) return error.BadShape;
                    const ct = rec.code orelse return error.MissingCode;
                    const N: c_int = @intCast(rec.shape[0]);
                    const K: c_int = @intCast(rec.shape[1]);
                    const st_raw = try fs.preadPartAlloc(allocator, rec, "streams");
                    defer allocator.free(st_raw);
                    const sr_raw = try fs.preadPartAlloc(allocator, rec, "s_row");
                    defer allocator.free(sr_raw);

                    const nwords: c_int = @intCast(st_raw.len / 4);
                    const st_arr = mlx.mlx_array_new_data(st_raw.ptr, &[_]c_int{nwords}, 1, .uint32);
                    defer _ = mlx.mlx_array_free(st_arr);
                    const sr_arr = mlx.mlx_array_new_data(sr_raw.ptr, &[_]c_int{N}, 1, .float16);
                    defer _ = mlx.mlx_array_free(sr_arr);
                    const unit_arr = kernels.makeUnitArray(rec.unit);
                    defer _ = mlx.mlx_array_free(unit_arr);

                    var os_opt: ?mlx.mlx_array = null;
                    defer if (os_opt) |o| {
                        _ = mlx.mlx_array_free(o);
                    };
                    if (rec.rot_out > 1) {
                        const os_raw = try fs.preadPartAlloc(allocator, rec, "out_signs");
                        defer allocator.free(os_raw);
                        os_opt = try signBytesToMlxU32(allocator, os_raw);
                    }
                    const si_opt: ?mlx.mlx_array = if (rec.sign_in) |sn| sign_map.get(sn) else null;

                    const pair = try registry.registerPacked(.{
                        .streams = st_arr,
                        .s_row = sr_arr,
                        .unit_arr = unit_arr,
                        .sign_in = si_opt,
                        .out_signs = os_opt,
                        .ct = ct,
                        .N = N,
                        .K = K,
                        .rot_in = rec.rot_in,
                        .rot_out = rec.rot_out,
                    });
                    const wk = try weightKeyAlloc(allocator, rec.name);
                    defer allocator.free(wk);
                    const sk = try scalesKeyAlloc(allocator, wk);
                    defer allocator.free(sk);
                    try putOwned(allocator, map, wk, pair.w);
                    try putOwned(allocator, map, sk, pair.sc);
                    n_packed_dense += 1;
                },
                else => return error.UnsupportedFitqKind,
            }
        }
    }

    {
        _ = mlx.mlx_clear_cache();
        var act_b: usize = 0;
        var cac_b: usize = 0;
        _ = mlx.mlx_get_active_memory(&act_b);
        _ = mlx.mlx_get_cache_memory(&cac_b);
        log.info("[fitq] phase3 done: exact={d} (f32_bf16={d}) mtp_mxfp4={d} int8={d} plain8={d} packed_dense={d} moe_banks={d} active={d}MB cache={d}MB\n", .{
            n_exact, n_f32_bf16, n_mtp_mxfp4, n_int8, n_plain8, n_packed_dense, moe_groups.count(), act_b >> 20, cac_b >> 20,
        });
    }

    // Phase 4: Pack each MoE group into ONE heterogeneous flat slab + exp_meta + s_row + out_signs + sign_in
    {
        var mit = moe_groups.iterator();
        while (mit.next()) |me| {
            const bank_base = me.key_ptr.*;
            const slots = me.value_ptr.items;
            if (slots.len == 0) continue;

            std.mem.sort(ExpertSlot, slots, {}, struct {
                fn lt(_: void, a: ExpertSlot, b: ExpertSlot) bool {
                    return a.eid < b.eid;
                }
            }.lt);
            const E = slots.len;
            for (slots, 0..) |sl, i| if (sl.eid != i) return error.NonContiguousExperts;

            const rec0 = slots[0].rec;
            if (rec0.shape.len != 2) return error.BadShape;
            const N: usize = rec0.shape[0];
            const K: usize = rec0.shape[1];
            const rot_in = rec0.rot_in;
            const rot_out = rec0.rot_out;

            // Compute total stream words across heterogeneous experts
            var total_words: usize = 0;
            var all_same_sign_in = true;
            const first_si_name = rec0.sign_in;
            for (slots) |sl| {
                const sp = sl.rec.parts.get("streams") orelse return error.MissingPart;
                total_words += sp.nbytes / 4;
                if (first_si_name != null and sl.rec.sign_in != null) {
                    if (!std.mem.eql(u8, first_si_name.?, sl.rec.sign_in.?)) all_same_sign_in = false;
                } else if (first_si_name != null or sl.rec.sign_in != null) {
                    all_same_sign_in = false;
                }
            }

            const tmp_a = std.heap.c_allocator;
            const slab_bytes = try tmp_a.alloc(u8, total_words * 4);
            defer tmp_a.free(slab_bytes);
            const sr_bytes = try allocator.alloc(u8, E * N * 2);
            defer allocator.free(sr_bytes);
            const os_words_per_e: usize = @max(1, N / 32);
            const os_words = try allocator.alloc(u32, E * os_words_per_e);
            defer allocator.free(os_words);
            @memset(os_words, 0);
            const meta = try allocator.alloc(u32, E * 6);
            defer allocator.free(meta);

            var si_per_e_words: ?[]u32 = null;
            defer if (si_per_e_words) |b| allocator.free(b);
            const si_words_per_e: usize = @max(1, K / 32);
            if (rot_in > 1 and !all_same_sign_in) {
                si_per_e_words = try allocator.alloc(u32, E * si_words_per_e);
                @memset(si_per_e_words.?, 0);
            }

            const word_offs = try allocator.alloc(usize, E);
            defer allocator.free(word_offs);
            const word_lens = try allocator.alloc(usize, E);
            defer allocator.free(word_lens);
            const si_recs = try allocator.alloc(?*const TensorRecord, E);
            defer allocator.free(si_recs);
            var word_cursor: usize = 0;
            for (slots, 0..) |sl, e| {
                const r = sl.rec;
                const ct = r.code orelse return error.MissingCode;
                const W: usize = ct.spec().W;
                const st_sp = r.parts.get("streams") orelse return error.MissingPart;
                const nw = st_sp.nbytes / 4;
                word_offs[e] = word_cursor;
                word_lens[e] = nw;
                if (si_per_e_words != null) {
                    const sn = r.sign_in orelse return error.MissingSignIn;
                    si_recs[e] = fs.tensors.getPtr(sn) orelse return error.MissingSignIn;
                } else {
                    si_recs[e] = null;
                }
                const unit_f: f32 = r.unit;
                meta[e * 6 + 0] = @intCast(word_cursor & 0xFFFFFFFF);
                meta[e * 6 + 1] = @intCast(word_cursor >> 32);
                meta[e * 6 + 2] = @intFromEnum(ct);
                meta[e * 6 + 3] = @intCast(W);
                meta[e * 6 + 4] = @bitCast(unit_f);
                meta[e * 6 + 5] = 0;
                word_cursor += nw;
            }

            const ReadJob = struct {
                fs: *const FitqStream,
                slots: []const ExpertSlot,
                word_offs: []const usize,
                word_lens: []const usize,
                si_recs: []const ?*const TensorRecord,
                slab_bytes: []u8,
                sr_bytes: []u8,
                os_words: []u32,
                si_per_e_words: ?[]u32,
                N: usize,
                K: usize,
                rot_out: usize,
                os_words_per_e: usize,
                si_words_per_e: usize,
                failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),

                fn runRange(self: *@This(), e0: usize, e1: usize) void {
                    const a = std.heap.c_allocator;
                    const os_tmp = if (self.rot_out > 1) (a.alloc(u8, self.N / 8) catch {
                        self.failed.store(true, .release);
                        return;
                    }) else null;
                    defer if (os_tmp) |t| a.free(t);
                    const si_tmp = if (self.si_per_e_words != null) (a.alloc(u8, self.K / 8) catch {
                        self.failed.store(true, .release);
                        return;
                    }) else null;
                    defer if (si_tmp) |t| a.free(t);

                    for (e0..e1) |e| {
                        if (self.failed.load(.acquire)) return;
                        const r = self.slots[e].rec;
                        const wo = self.word_offs[e];
                        const nw = self.word_lens[e];
                        self.fs.preadPartInto(r, "streams", self.slab_bytes[wo * 4 .. (wo + nw) * 4]) catch {
                            self.failed.store(true, .release);
                            return;
                        };
                        self.fs.preadPartInto(r, "s_row", self.sr_bytes[e * self.N * 2 .. (e + 1) * self.N * 2]) catch {
                            self.failed.store(true, .release);
                            return;
                        };
                        if (os_tmp) |ot| {
                            self.fs.preadPartInto(r, "out_signs", ot) catch {
                                self.failed.store(true, .release);
                                return;
                            };
                            for (0..self.os_words_per_e) |wi| {
                                var wv: u32 = 0;
                                for (0..4) |b| {
                                    const idx = wi * 4 + b;
                                    if (idx < ot.len) wv |= @as(u32, ot[idx]) << @intCast(b * 8);
                                }
                                self.os_words[e * self.os_words_per_e + wi] = wv;
                            }
                        }
                        if (self.si_per_e_words) |siw| {
                            const s_rec = self.si_recs[e].?;
                            const st = si_tmp.?;
                            self.fs.preadPartInto(s_rec, "bits", st) catch {
                                self.failed.store(true, .release);
                                return;
                            };
                            for (0..self.si_words_per_e) |wi| {
                                var wv: u32 = 0;
                                for (0..4) |b| {
                                    const idx = wi * 4 + b;
                                    if (idx < st.len) wv |= @as(u32, st[idx]) << @intCast(b * 8);
                                }
                                siw[e * self.si_words_per_e + wi] = wv;
                            }
                        }
                    }
                }
            };

            var job = ReadJob{
                .fs = &fs,
                .slots = slots,
                .word_offs = word_offs,
                .word_lens = word_lens,
                .si_recs = si_recs,
                .slab_bytes = slab_bytes,
                .sr_bytes = sr_bytes,
                .os_words = os_words,
                .si_per_e_words = si_per_e_words,
                .N = N,
                .K = K,
                .rot_out = rot_out,
                .os_words_per_e = os_words_per_e,
                .si_words_per_e = si_words_per_e,
            };
            const n_threads: usize = if (E >= 16) @min(@as(usize, 8), E) else 1;
            if (n_threads <= 1) {
                job.runRange(0, E);
            } else {
                var handles: [8]?std.Thread = @splat(null);
                const chunk = (E + n_threads - 1) / n_threads;
                for (0..n_threads) |ti| {
                    const e0 = ti * chunk;
                    if (e0 >= E) break;
                    const e1 = @min(E, e0 + chunk);
                    if (ti == 0) continue;
                    handles[ti] = try std.Thread.spawn(.{}, ReadJob.runRange, .{ &job, e0, e1 });
                }
                job.runRange(0, @min(E, chunk));
                for (handles) |h| if (h) |th| th.join();
            }
            if (job.failed.load(.acquire)) return error.ReadFailed;

            const slab_arr = mlx.mlx_array_new_data(slab_bytes.ptr, &[_]c_int{@intCast(total_words)}, 1, .uint32);
            defer _ = mlx.mlx_array_free(slab_arr);
            const sr_arr = mlx.mlx_array_new_data(sr_bytes.ptr, &[_]c_int{ @intCast(E), @intCast(N) }, 2, .float16);
            defer _ = mlx.mlx_array_free(sr_arr);
            const os_arr = mlx.mlx_array_new_data(@ptrCast(os_words.ptr), &[_]c_int{ @intCast(E), @intCast(os_words_per_e) }, 2, .uint32);
            defer _ = mlx.mlx_array_free(os_arr);
            const meta_arr = mlx.mlx_array_new_data(@ptrCast(meta.ptr), &[_]c_int{ @intCast(E), 6 }, 2, .uint32);
            defer _ = mlx.mlx_array_free(meta_arr);

            var si_shared: ?mlx.mlx_array = null;
            var si_per_e_arr: ?mlx.mlx_array = null;
            defer if (si_per_e_arr) |a| {
                _ = mlx.mlx_array_free(a);
            };
            if (rot_in > 1) {
                if (all_same_sign_in) {
                    si_shared = if (first_si_name) |sn| sign_map.get(sn) else null;
                } else if (si_per_e_words) |siw| {
                    si_per_e_arr = mlx.mlx_array_new_data(@ptrCast(siw.ptr), &[_]c_int{ @intCast(E), @intCast(si_words_per_e) }, 2, .uint32);
                }
            }

            const pair = try registry.registerMoeBank(.{
                .streams = slab_arr,
                .s_row = sr_arr,
                .out_signs = os_arr,
                .exp_meta = meta_arr,
                .sign_in_shared = si_shared,
                .sign_in_per_expert = si_per_e_arr,
                .E = @intCast(E),
                .N = @intCast(N),
                .K = @intCast(K),
                .rot_in = rot_in,
                .rot_out = rot_out,
            });
            const wk = try std.fmt.allocPrint(allocator, "{s}.weight", .{bank_base});
            defer allocator.free(wk);
            const sk = try std.fmt.allocPrint(allocator, "{s}.scales", .{bank_base});
            defer allocator.free(sk);
            try putOwned(allocator, map, wk, pair.w);
            try putOwned(allocator, map, sk, pair.sc);
            // For GLM-5.3 / HF `*.mlp.experts.gate_up` banks (kda_hybrid expects separate gate_proj + up_proj),
            // expose zero-copy half-slice views sharing the exact same GPU slab with zero extra RAM!
            if (std.mem.endsWith(u8, bank_base, ".mlp.experts.gate_up") and N % 32 == 0 and (rot_out <= 1 or (N / 2) % rot_out == 0)) {
                const stem = bank_base[0 .. bank_base.len - "gate_up".len];
                const half_n: c_int = @intCast(N / 2);
                const gp = try registry.registerMoeBank(.{
                    .streams = slab_arr, .s_row = sr_arr, .out_signs = os_arr, .exp_meta = meta_arr,
                    .sign_in_shared = si_shared, .sign_in_per_expert = si_per_e_arr,
                    .E = @intCast(E), .N = half_n, .N_full = @intCast(N), .row_off = 0, .K = @intCast(K),
                    .rot_in = rot_in, .rot_out = rot_out,
                });
                const up = try registry.registerMoeBank(.{
                    .streams = slab_arr, .s_row = sr_arr, .out_signs = os_arr, .exp_meta = meta_arr,
                    .sign_in_shared = si_shared, .sign_in_per_expert = si_per_e_arr,
                    .E = @intCast(E), .N = half_n, .N_full = @intCast(N), .row_off = half_n, .K = @intCast(K),
                    .rot_in = rot_in, .rot_out = rot_out,
                });
                const gw = try std.fmt.allocPrint(allocator, "{s}gate_proj.weight", .{stem}); defer allocator.free(gw);
                const gs = try std.fmt.allocPrint(allocator, "{s}gate_proj.scales", .{stem}); defer allocator.free(gs);
                const uw = try std.fmt.allocPrint(allocator, "{s}up_proj.weight", .{stem}); defer allocator.free(uw);
                const us = try std.fmt.allocPrint(allocator, "{s}up_proj.scales", .{stem}); defer allocator.free(us);
                try putOwned(allocator, map, gw, gp.w);
                try putOwned(allocator, map, gs, gp.sc);
                try putOwned(allocator, map, uw, up.w);
                try putOwned(allocator, map, us, up.sc);
            }
            n_moe_banks += 1;
            if (n_moe_banks % 5 == 0 or n_moe_banks == 1 or n_moe_banks == moe_groups.count()) {
                _ = mlx.mlx_clear_cache();
                var act_b: usize = 0;
                var cac_b: usize = 0;
                _ = mlx.mlx_get_active_memory(&act_b);
                _ = mlx.mlx_get_cache_memory(&cac_b);
                log.info("[fitq] bank {d}/{d} {s} ({d}MB) active={d}MB cache={d}MB\n", .{
                    n_moe_banks, moe_groups.count(), bank_base, (total_words * 4) >> 20, act_b >> 20, cac_b >> 20,
                });
                if ((act_b >> 20) > 320 * 1024) return error.OutOfMemory;
            }
        }
    }

    log.info("[fitq] loaded exact={d} int8row={d} plain8={d} packed_dense={d} moe_banks={d} on_disk_tables={d}\n", .{
        n_exact, n_int8, n_plain8, n_packed_dense, n_moe_banks, n_skipped_tables,
    });
    _ = mlx.mlx_clear_cache();
    return true;
}
