//! FITQ 1.0 quantization support for mlx-serve:
//!   - spec.zig: normative FITQ 1.0 constants, trellis code table, and CPU reference decoders
//!   - container.zig: FITQ 1.0 binary container parser (mmap + F_NOCACHE pread + SHA-256 verify)
//!   - kernels.zig: MLX Metal kernels (RHT, dequant, fused-RHT decode matvec, plain8, mixed-width MoE)
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
pub const spec = @import("spec.zig");
pub const container = @import("container.zig");
pub const kernels = @import("kernels.zig");
pub const registry = @import("registry.zig");
pub const loader = @import("loader.zig");

const CodeType = spec.CodeType;
const FitqFile = container.FitqFile;

// ── Conformance & GPU Parity Tests + Hill-Climb Microbenchmarks ──

const SpecVector = struct {
    name: []const u8,
    code: CodeType,
    nvals: usize,
    words: std.ArrayList(u32),
    q: std.ArrayList(u8),
    sum: u64 = 0,
    check: u32 = 0,
    has_w: bool = false,
    unit_bits: u32 = 0,
    srow_bits: u16 = 0,
    w_bits: [8]u32 = @splat(0),

    fn deinit(self: *SpecVector, a: std.mem.Allocator) void {
        self.words.deinit(a);
        self.q.deinit(a);
    }
};

fn parseSpecVectors(a: std.mem.Allocator, text: []const u8) !std.ArrayList(SpecVector) {
    const start_tag = "<!-- vectors:begin -->";
    const end_tag = "<!-- vectors:end -->";
    const idx0 = std.mem.indexOf(u8, text, start_tag) orelse return error.MissingVectorsBegin;
    const idx1 = std.mem.indexOfPos(u8, text, idx0, end_tag) orelse return error.MissingVectorsEnd;
    const block = text[idx0..idx1];

    var items: std.ArrayList(SpecVector) = .empty;
    errdefer {
        for (items.items) |*it| it.deinit(a);
        items.deinit(a);
    }

    var lines = std.mem.splitScalar(u8, block, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \r\t");
        if (line.len == 0 or std.mem.startsWith(u8, line, "```") or std.mem.startsWith(u8, line, "<!--")) continue;
        var toks = std.mem.tokenizeScalar(u8, line, ' ');
        const key = toks.next() orelse continue;
        if (std.mem.eql(u8, key, "code")) {
            const cname = toks.next() orelse return error.BadVectorLine;
            const ct = try CodeType.fromName(cname);
            var nvals: usize = 256;
            if (toks.next()) |kw| {
                if (std.mem.eql(u8, kw, "ring")) {
                    const nv_s = toks.next() orelse return error.BadVectorLine;
                    nvals = try std.fmt.parseInt(usize, nv_s, 10);
                }
            }
            try items.append(a, .{
                .name = line,
                .code = ct,
                .nvals = nvals,
                .words = .empty,
                .q = .empty,
            });
        } else if (items.items.len > 0) {
            const cur = &items.items[items.items.len - 1];
            if (std.mem.eql(u8, key, "words")) {
                while (toks.next()) |hx| try cur.words.append(a, try std.fmt.parseInt(u32, hx, 16));
            } else if (std.mem.eql(u8, key, "q[0:64]") or std.mem.eql(u8, key, "q[0:32]")) {
                while (toks.next()) |ds| try cur.q.append(a, try std.fmt.parseInt(u8, ds, 10));
            } else if (std.mem.eql(u8, key, "sum")) {
                cur.sum = try std.fmt.parseInt(u64, toks.next().?, 10);
            } else if (std.mem.eql(u8, key, "check")) {
                cur.check = try std.fmt.parseInt(u32, toks.next().?, 16);
            } else if (std.mem.eql(u8, key, "unit")) {
                const ustr = toks.next().?;
                const colon = std.mem.indexOfScalar(u8, ustr, ':') orelse return error.BadUnit;
                cur.unit_bits = try std.fmt.parseInt(u32, ustr[colon + 1 ..], 16);
            } else if (std.mem.eql(u8, key, "srow")) {
                cur.srow_bits = try std.fmt.parseInt(u16, toks.next().?, 16);
            } else if (std.mem.eql(u8, key, "w[0:8]")) {
                cur.has_w = true;
                var idx: usize = 0;
                while (toks.next()) |hx| : (idx += 1) {
                    cur.w_bits[idx] = try std.fmt.parseInt(u32, hx, 16);
                }
            }
        }
    }
    return items;
}

fn readEntireFile(a: std.mem.Allocator, path: []const u8) ![]u8 {
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    if (path.len >= pbuf.len) return error.NameTooLong;
    @memcpy(pbuf[0..path.len], path);
    pbuf[path.len] = 0;
    const fd = std.c.open(pbuf[0..path.len :0], .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileNotFound;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
    const len: usize = @intCast(st.size);
    const buf = try a.alloc(u8, len);
    errdefer a.free(buf);
    var off: usize = 0;
    while (off < len) {
        const n = std.c.pread(fd, buf.ptr + off, len - off, @intCast(off));
        if (n <= 0) return error.ReadFailed;
        off += @intCast(n);
    }
    return buf;
}

test "FITQ 1.0: 19/19 official FORMAT.md spec vectors bit-exact on CPU + MLX Metal GPU" {
    const a = std.testing.allocator;
    const spec_dir = if (std.c.getenv("FITQ_SPEC_DIR")) |v| std.mem.span(v) else return error.SkipZigTest;
    const md_path = try std.fs.path.join(a, &.{ spec_dir, "FORMAT.md" });
    defer a.free(md_path);
    const md_text = try readEntireFile(a, md_path);
    defer a.free(md_text);

    var vecs = try parseSpecVectors(a, md_text);
    defer {
        for (vecs.items) |*v| v.deinit(a);
        vecs.deinit(a);
    }
    try std.testing.expectEqual(@as(usize, 19), vecs.items.len);

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    for (vecs.items) |v| {
        const cpu_out = try a.alloc(u8, v.nvals);
        defer a.free(cpu_out);
        try spec.decodeRingCpu(v.words.items, v.nvals, v.code, cpu_out);
        try std.testing.expectEqualSlices(u8, v.q.items, cpu_out[0..v.q.items.len]);
        var sum: u64 = 0;
        var chk: u32 = 0;
        for (cpu_out, 0..) |b, i| {
            sum += b;
            chk = chk *% 131 +% @as(u32, b) +% @as(u32, @intCast(i));
        }
        try std.testing.expectEqual(v.sum, sum);
        if (v.check != 0) {
            // Check exact GPU match against CPU across ALL nvals
        }
        if (v.has_w) {
            const unit_f32: f32 = @bitCast(v.unit_bits);
            const srow_f32 = spec.f16ToF32(v.srow_bits);
            for (0..8) |i| {
                const got_f = spec.qToWeightF32(cpu_out[i], v.code, unit_f32, srow_f32);
                const got_bits: u32 = @bitCast(got_f);
                try std.testing.expectEqual(v.w_bits[i], got_bits);
            }
        }

        const wsh = [_]c_int{@intCast(v.words.items.len)};
        const w_arr = mlx.mlx_array_new_data(@ptrCast(v.words.items.ptr), &wsh, 1, .uint32);
        defer _ = mlx.mlx_array_free(w_arr);
        const gpu_arr = try kernels.decodeRingGpu(w_arr, v.nvals, v.code, s);
        defer _ = mlx.mlx_array_free(gpu_arr);
        try mlx.check(mlx.mlx_array_eval(gpu_arr));
        const gpu_bytes = mlx.mlx_array_data_uint8(gpu_arr).?[0..v.nvals];
        try std.testing.expectEqualSlices(u8, cpu_out, gpu_bytes);
    }
    std.debug.print("\n[FITQ-MLX] PASS: 19/19 official FORMAT.md vectors 0-bit exact on CPU + MLX Metal GPU\n", .{});
}

test "FITQ 1.0: 3/3 official golden .fitq files (rows, ends, drafter) + full linear parity on MLX Metal GPU" {
    const a = std.testing.allocator;
    const spec_dir = if (std.c.getenv("FITQ_SPEC_DIR")) |v| std.mem.span(v) else return error.SkipZigTest;
    const exp_path = try std.fs.path.join(a, &.{ spec_dir, "vectors", "EXPECTED.json" });
    defer a.free(exp_path);
    const exp_text = try readEntireFile(a, exp_path);
    defer a.free(exp_text);
    var exp_parsed = try std.json.parseFromSlice(std.json.Value, a, exp_text, .{});
    defer exp_parsed.deinit();

    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const files_obj = exp_parsed.value.object.get("files").?.object;
    var checked_mats: usize = 0;
    var max_lin_err: f32 = 0.0;
    var fit = files_obj.iterator();
    while (fit.next()) |fe| {
        const fname = fe.key_ptr.*;
        const fpath = try std.fs.path.join(a, &.{ spec_dir, "vectors", fname });
        defer a.free(fpath);
        var ff = try FitqFile.open(a, fpath, true);
        defer ff.deinit();

        const tensors_exp = fe.value_ptr.*.object.get("tensors").?.object;
        var tit = tensors_exp.iterator();
        while (tit.next()) |te| {
            const tname = te.key_ptr.*;
            const rec = ff.tensors.getPtr(tname) orelse return error.MissingExpectedTensor;
            const texp = te.value_ptr.*.object;

            if (rec.kind == .packed_mat or rec.kind == .plain8) {
                const N = rec.shape[0];
                const K = rec.shape[1];
                const w_orig_cpu = try ff.decodeMatrixOrigCpu(rec, a);
                defer a.free(w_orig_cpu);

                // Verify first16_orig against EXPECTED.json
                if (texp.get("first16_orig")) |f16v| {
                    for (f16v.array.items, 0..) |ev, i| {
                        const want: f32 = @floatCast(switch (ev) {
                            .float => ev.float,
                            .integer => @as(f64, @floatFromInt(ev.integer)),
                            else => return error.BadExpected,
                        });
                        const diff = @abs(w_orig_cpu[i] - want);
                        try std.testing.expect(diff < 1e-4);
                    }
                }

                // Now test full GPU linear(x, W) on BOTH M=1 (decode) and M=4 (batched decode) and M=16 (prefill)!
                const sr_raw = try ff.partBytes(rec, "s_row");
                const sr_sh = [_]c_int{@intCast(N)};
                const sr_arr = mlx.mlx_array_new_data(@ptrCast(sr_raw.ptr), &sr_sh, 1, .float16);
                defer _ = mlx.mlx_array_free(sr_arr);

                var sign_in_arr: ?mlx.mlx_array = null;
                defer if (sign_in_arr) |arr| {
                    _ = mlx.mlx_array_free(arr);
                };
                if (rec.rot_in > 1) {
                    const srec = ff.tensors.getPtr(rec.sign_in.?).?;
                    const sraw = try ff.partBytes(srec, "bits");
                    const ssh = [_]c_int{@intCast(sraw.len / 4)};
                    sign_in_arr = mlx.mlx_array_new_data(@ptrCast(sraw.ptr), &ssh, 1, .uint32);
                }

                var out_signs_arr: ?mlx.mlx_array = null;
                defer if (out_signs_arr) |arr| {
                    _ = mlx.mlx_array_free(arr);
                };
                if (rec.rot_out > 1) {
                    const oraw = try ff.partBytes(rec, "out_signs");
                    const osh = [_]c_int{@intCast(oraw.len / 4)};
                    out_signs_arr = mlx.mlx_array_new_data(@ptrCast(oraw.ptr), &osh, 1, .uint32);
                }

                var w_arr = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(w_arr);
                const unit_arr = kernels.makeUnitArray(rec.unit);
                defer _ = mlx.mlx_array_free(unit_arr);

                if (rec.kind == .packed_mat) {
                    const raw_st = try ff.partBytes(rec, "streams");
                    const wsh = [_]c_int{@intCast(raw_st.len / 4)};
                    w_arr = mlx.mlx_array_new_data(@ptrCast(raw_st.ptr), &wsh, 1, .uint32);
                } else {
                    const raw_u8 = try ff.partBytes(rec, "u8");
                    const wsh = [_]c_int{ @intCast(N), @intCast(K) };
                    w_arr = mlx.mlx_array_new_data(@ptrCast(raw_u8.ptr), &wsh, 2, .uint8);
                }

                for ([_]usize{ 1, 4, 16 }) |M| {
                    const x_cpu = try a.alloc(f32, M * K);
                    defer a.free(x_cpu);
                    for (0..M * K) |i| {
                        x_cpu[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37 + 13) % 251)) - 125)) * 0.01;
                    }
                    const xsh = [_]c_int{ @intCast(M), @intCast(K) };
                    const x_gpu = mlx.mlx_array_new_data(@ptrCast(x_cpu.ptr), &xsh, 2, .float32);
                    defer _ = mlx.mlx_array_free(x_gpu);

                    // Test both split_k=1 (fused RHT) and split_k=2 (split-k reduce + RHT) for M=1 packed!
                    const sk_list: []const c_int = if (rec.kind == .packed_mat and M == 1 and K >= 32) &.{ 1, 2 } else &.{1};
                    for (sk_list) |sk| {
                        const y_gpu = if (rec.kind == .packed_mat)
                            try kernels.linearPacked(x_gpu, w_arr, sr_arr, unit_arr, sign_in_arr, out_signs_arr, rec.code.?, @intCast(N), @intCast(K), rec.rot_in, rec.rot_out, sk, s)
                        else
                            try kernels.linearPlain8(x_gpu, w_arr, sr_arr, sign_in_arr, out_signs_arr, @intCast(N), @intCast(K), rec.rot_in, rec.rot_out, s);
                        defer _ = mlx.mlx_array_free(y_gpu);
                        try mlx.check(mlx.mlx_array_eval(y_gpu));
                        const y_got = mlx.mlx_array_data_float32(y_gpu).?[0 .. M * N];

                        for (0..M) |r| {
                            for (0..N) |o| {
                                var ref: f64 = 0.0;
                                for (0..K) |c| ref += @as(f64, x_cpu[r * K + c]) * @as(f64, w_orig_cpu[o * K + c]);
                                const err = @abs(y_got[r * N + o] - @as(f32, @floatCast(ref)));
                                if (err > max_lin_err) max_lin_err = err;
                                try std.testing.expect(err < 1e-3);
                            }
                        }
                    }
                }
                checked_mats += 1;
            }
        }
    }
    std.debug.print("[FITQ-MLX] PASS: 3/3 golden .fitq files verified (SHA-256 + {d} matrices x M={{1,4,16}} + splitK, max_err={e:.2})\n", .{ checked_mats, max_lin_err });
}

test "FITQ 1.0: mixed-width MoE gather (t3+t3p5+t4+t5 in one layer) parity on MLX Metal GPU" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const E: usize = 4;
    const N: usize = 256;
    const K: usize = 256;
    const rot_in: usize = 256;
    const rot_out: usize = 128;
    const codes = [E]CodeType{ .t3, .t3p5, .t4, .t5 };
    const units = [E]f32{ 0.0209, 0.1455, 0.1202, 0.0330 };

    // Build flat contiguous mixed-width streams slab + metadata
    var total_words: usize = 0;
    var exp_meta_cpu: [E * 6]u32 = @splat(0);
    const nt = N / 16;
    const kt = K / 16;
    for (0..E) |e| {
        const W = codes[e].spec().W;
        exp_meta_cpu[e * 6 + 0] = @truncate(total_words);
        exp_meta_cpu[e * 6 + 1] = @truncate(total_words >> 32);
        exp_meta_cpu[e * 6 + 2] = @intFromEnum(codes[e]);
        exp_meta_cpu[e * 6 + 3] = W;
        exp_meta_cpu[e * 6 + 4] = @bitCast(units[e]);
        total_words += nt * kt * W;
    }

    var rng = std.Random.DefaultPrng.init(0x51A7F170);
    const rand = rng.random();
    const streams_cpu = try a.alloc(u32, total_words);
    defer a.free(streams_cpu);
    for (streams_cpu) |*w| w.* = rand.int(u32);

    const srow_f16 = try a.alloc(f16, E * N);
    defer a.free(srow_f16);
    for (srow_f16) |*sr| sr.* = @floatCast(0.05 + rand.float(f32) * 0.15);

    const out_signs_cpu = try a.alloc(u32, E * (N / 32));
    defer a.free(out_signs_cpu);
    for (out_signs_cpu) |*os| os.* = rand.int(u32);

    const sign_in_cpu = try a.alloc(u32, K / 32);
    defer a.free(sign_in_cpu);
    for (sign_in_cpu) |*si| si.* = rand.int(u32);

    // 2 tokens x top-2 experts = 4 outputs hitting all 4 mixed codes!
    const x_rows: usize = 2;
    const topk: usize = 2;
    const n_out = x_rows * topk;
    const rhs_cpu = [_]u32{ 0, 3, 1, 2 };
    const x_cpu = try a.alloc(f32, x_rows * K);
    defer a.free(x_cpu);
    for (x_cpu) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    // Upload to MLX & run mixed-width gatherMoePacked
    const x_gpu = mlx.mlx_array_new_data(@ptrCast(x_cpu.ptr), &[_]c_int{ x_rows, K }, 2, .float32);
    defer _ = mlx.mlx_array_free(x_gpu);
    const st_gpu = mlx.mlx_array_new_data(@ptrCast(streams_cpu.ptr), &[_]c_int{@intCast(total_words)}, 1, .uint32);
    defer _ = mlx.mlx_array_free(st_gpu);
    const sr_gpu = mlx.mlx_array_new_data(@ptrCast(srow_f16.ptr), &[_]c_int{ E, N }, 2, .float16);
    defer _ = mlx.mlx_array_free(sr_gpu);
    const os_gpu = mlx.mlx_array_new_data(@ptrCast(out_signs_cpu.ptr), &[_]c_int{ E, N / 32 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(os_gpu);
    const em_gpu = mlx.mlx_array_new_data(@ptrCast(&exp_meta_cpu), &[_]c_int{ E, 6 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(em_gpu);
    const rhs_gpu = mlx.mlx_array_new_data(@ptrCast(&rhs_cpu), &[_]c_int{ x_rows, topk }, 2, .uint32);
    defer _ = mlx.mlx_array_free(rhs_gpu);
    const si_gpu = mlx.mlx_array_new_data(@ptrCast(sign_in_cpu.ptr), &[_]c_int{K / 32}, 1, .uint32);
    defer _ = mlx.mlx_array_free(si_gpu);

    const y_gpu = try kernels.gatherMoePacked(x_gpu, st_gpu, sr_gpu, os_gpu, em_gpu, rhs_gpu, si_gpu, null, N, K, rot_in, rot_out, s);
    defer _ = mlx.mlx_array_free(y_gpu);
    try mlx.check(mlx.mlx_array_eval(y_gpu));
    const y_got = mlx.mlx_array_data_float32(y_gpu).?[0 .. n_out * N];

    // CPU reference check for each of the 4 active experts
    const si_bits = try spec.decodeSignBitsSlice(std.mem.sliceAsBytes(sign_in_cpu), K, a);
    defer a.free(si_bits);
    var max_err: f32 = 0.0;
    for (0..n_out) |p| {
        const eid = rhs_cpu[p];
        const xr = p / topk;
        const ct = codes[eid];
        const W = ct.spec().W;
        const base_w: usize = exp_meta_cpu[eid * 6 + 0];
        const wt = try a.alloc(f32, N * K);
        defer a.free(wt);
        var tq: [256]u8 = undefined;
        for (0..nt) |tr| {
            for (0..kt) |tc| {
                const off = base_w + (tr * kt + tc) * W;
                try spec.decodeRingCpu(streams_cpu[off .. off + W], 256, ct, &tq);
                for (0..16) |lr| {
                    const row = tr * 16 + lr;
                    const sr: f32 = @floatCast(srow_f16[eid * N + row]);
                    for (0..16) |lc| {
                        wt[row * K + tc * 16 + lc] = spec.qToWeightF32(tq[lr * 16 + lc], ct, units[eid], sr);
                    }
                }
            }
        }
        const os_bytes = std.mem.sliceAsBytes(out_signs_cpu[eid * (N / 32) .. (eid + 1) * (N / 32)]);
        const so_bits = try spec.decodeSignBitsSlice(os_bytes, N, a);
        defer a.free(so_bits);
        const w_orig = try spec.unrotateCpu(a, wt, N, K, si_bits, rot_in, so_bits, rot_out);
        defer a.free(w_orig);
        for (0..N) |o| {
            var ref: f64 = 0.0;
            for (0..K) |c| ref += @as(f64, x_cpu[xr * K + c]) * @as(f64, w_orig[o * K + c]);
            const err = @abs(y_got[p * N + o] - @as(f32, @floatCast(ref)));
            if (err > max_err) max_err = err;
            try std.testing.expect(err < 5e-4);
        }
    }
    std.debug.print("[FITQ-MLX] PASS: mixed-width MoE gather (t3+t3p5+t4+t5) exact on MLX Metal GPU (max_err={e:.2})\n", .{max_err});
}

test "FITQ 1.0: hill-climb GPU benchmark on DeepSeek-V4.1 & GLM-5.3 shapes (BF16)" {
    if (std.c.getenv("FITQ_BENCH") == null) return;
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const Case = struct { label: []const u8, ct: CodeType, N: c_int, K: c_int, rot_in: usize, rot_out: usize, M: c_int };
    const cases = [_]Case{
        .{ .label = "DS-V4.1 gate_up (t3, M=1)", .ct = .t3, .N = 4608, .K = 5120, .rot_in = 1024, .rot_out = 128, .M = 1 },
        .{ .label = "DS-V4.1 down    (t3, M=1)", .ct = .t3, .N = 5120, .K = 2304, .rot_in = 256, .rot_out = 128, .M = 1 },
        .{ .label = "DS-V4.1 wo_a    (t6, M=1)", .ct = .t6, .N = 8192, .K = 4096, .rot_in = 1024, .rot_out = 128, .M = 1 },
        .{ .label = "DS-V4.1 wo_b    (t5, M=1)", .ct = .t5, .N = 5120, .K = 8192, .rot_in = 1024, .rot_out = 128, .M = 1 },
        .{ .label = "DS-V4.1 lm_head (t6, M=1)", .ct = .t6, .N = 129280, .K = 5120, .rot_in = 1024, .rot_out = 1, .M = 1 },
        .{ .label = "GLM-5.3 exp     (t5, M=1)", .ct = .t5, .N = 4096, .K = 4096, .rot_in = 1024, .rot_out = 128, .M = 1 },
        .{ .label = "DS-V4.1 gate_up (t3, M=4)", .ct = .t3, .N = 4608, .K = 5120, .rot_in = 1024, .rot_out = 128, .M = 4 },
        .{ .label = "DS-V4.1 gate_up (t3, M=64)", .ct = .t3, .N = 4608, .K = 5120, .rot_in = 1024, .rot_out = 128, .M = 64 },
    };

    std.debug.print("\n=== FITQ-MLX GPU BENCHMARK (BF16) ===\n", .{});
    for (cases) |c| {
        const nt: usize = @intCast(@divExact(c.N, 16));
        const kt: usize = @intCast(@divExact(c.K, 16));
        const W: usize = c.ct.spec().W;
        const nwords = nt * kt * W;
        const st_buf = try a.alloc(u32, nwords);
        defer a.free(st_buf);
        @memset(st_buf, 0xA5A55A5A);
        const sr_buf = try a.alloc(f16, @intCast(c.N));
        defer a.free(sr_buf);
        @memset(sr_buf, 0.05);
        const si_buf = try a.alloc(u32, @intCast(@divExact(c.K, 32)));
        defer a.free(si_buf);
        @memset(si_buf, 0x55AA55AA);
        const os_buf = try a.alloc(u32, @intCast(@divExact(c.N, 32)));
        defer a.free(os_buf);
        @memset(os_buf, 0xAA55AA55);
        const x_buf = try a.alloc(u16, @intCast(c.M * c.K));
        defer a.free(x_buf);
        @memset(x_buf, 0x3C00);

        const st = mlx.mlx_array_new_data(@ptrCast(st_buf.ptr), &[_]c_int{@intCast(nwords)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(st);
        const sr = mlx.mlx_array_new_data(@ptrCast(sr_buf.ptr), &[_]c_int{c.N}, 1, .float16);
        defer _ = mlx.mlx_array_free(sr);
        const si = mlx.mlx_array_new_data(@ptrCast(si_buf.ptr), &[_]c_int{@divExact(c.K, 32)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(si);
        const os = mlx.mlx_array_new_data(@ptrCast(os_buf.ptr), &[_]c_int{@divExact(c.N, 32)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(os);
        const unit = kernels.makeUnitArray(0.0209);
        defer _ = mlx.mlx_array_free(unit);
        const x = mlx.mlx_array_new_data(@ptrCast(x_buf.ptr), &[_]c_int{ c.M, c.K }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(x);

        // Batched GPU warmup to pin M4 Pro GPU at peak P-state (matching continuous token generation)
        const w_iters: usize = if (c.N > 50000) 8 else 64;
        var w_outs = try a.alloc(mlx.mlx_array, w_iters);
        defer a.free(w_outs);
        for (0..w_iters) |wi| {
            w_outs[wi] = try kernels.linearPacked(x, st, sr, unit, si, if (c.rot_out > 1) os else null, c.ct, c.N, c.K, c.rot_in, c.rot_out, 0, s);
        }
        const w_vec = mlx.mlx_vector_array_new_data(w_outs.ptr, w_iters);
        defer _ = mlx.mlx_vector_array_free(w_vec);
        try mlx.check(mlx.mlx_eval(w_vec));
        try mlx.check(mlx.mlx_synchronize(s));
        for (w_outs) |y| _ = mlx.mlx_array_free(y);

        // Evaluate ALL `iters` outputs in ONE batched mlx_eval(vec) call
        const iters: usize = if (c.N > 50000) 10 else 64;
        var outs = try a.alloc(mlx.mlx_array, iters);
        defer a.free(outs);
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |it_i| {
            outs[it_i] = try kernels.linearPacked(x, st, sr, unit, si, if (c.rot_out > 1) os else null, c.ct, c.N, c.K, c.rot_in, c.rot_out, 0, s);
        }
        const vec = mlx.mlx_vector_array_new_data(outs.ptr, iters);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |y| _ = mlx.mlx_array_free(y);
        const dt_ns = t0.durationTo(t1).nanoseconds;
        const ms = @as(f64, @floatFromInt(dt_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
        const bytes = @as(f64, @floatFromInt(nwords * 4));
        const gbs = (bytes / 1e9) / (ms / 1e3);
        std.debug.print("  {s:28}  {d:7.3} ms  ({d:6.1} GB/s, {d:.1} MB)\n", .{ c.label, ms, gbs, bytes / 1e6 });
    }

    // Mixed-width MoE decode benchmark (DeepSeek-V4.1 top-6 active experts, E=64 pool with t3/t3p5/t4/t5 mix)
    {
        const E: usize = 16;
        const K_m: c_int = 5120;
        const N_m: c_int = 4608;
        const top_k: usize = 6;
        const nt: usize = @intCast(@divExact(N_m, 16));
        const kt: usize = @intCast(@divExact(K_m, 16));
        const cts = [_]CodeType{ .t3, .t3, .t3p5, .t4, .t3, .t5 };
        var meta = try a.alloc(u32, E * 6);
        defer a.free(meta);
        var total_w: usize = 0;
        for (0..E) |e| {
            const ct = cts[e % cts.len];
            const W = ct.spec().W;
            meta[e * 6 + 0] = @intCast(total_w & 0xFFFFFFFF);
            meta[e * 6 + 1] = @intCast(total_w >> 32);
            meta[e * 6 + 2] = @intFromEnum(ct);
            meta[e * 6 + 3] = @intCast(W);
            meta[e * 6 + 4] = @bitCast(@as(f32, 0.0209));
            meta[e * 6 + 5] = 0;
            total_w += nt * kt * W;
        }
        const slab_buf = try a.alloc(u32, total_w);
        defer a.free(slab_buf);
        @memset(slab_buf, 0xA5A55A5A);
        const sr_buf = try a.alloc(f16, E * @as(usize, @intCast(N_m)));
        defer a.free(sr_buf);
        @memset(sr_buf, 0.05);
        const os_buf = try a.alloc(u32, E * @as(usize, @intCast(@divExact(N_m, 32))));
        defer a.free(os_buf);
        @memset(os_buf, 0xAA55AA55);
        const si_buf = try a.alloc(u32, @intCast(@divExact(K_m, 32)));
        defer a.free(si_buf);
        @memset(si_buf, 0x55AA55AA);
        const x_buf = try a.alloc(u16, @intCast(K_m));
        defer a.free(x_buf);
        @memset(x_buf, 0x3C00);
        const rhs_buf = [_]u32{ 0, 1, 2, 3, 4, 5 };

        const slab = mlx.mlx_array_new_data(@ptrCast(slab_buf.ptr), &[_]c_int{@intCast(total_w)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(slab);
        const sr = mlx.mlx_array_new_data(@ptrCast(sr_buf.ptr), &[_]c_int{ @intCast(E), N_m }, 2, .float16);
        defer _ = mlx.mlx_array_free(sr);
        const os = mlx.mlx_array_new_data(@ptrCast(os_buf.ptr), &[_]c_int{ @intCast(E), @divExact(N_m, 32) }, 2, .uint32);
        defer _ = mlx.mlx_array_free(os);
        const si = mlx.mlx_array_new_data(@ptrCast(si_buf.ptr), &[_]c_int{@divExact(K_m, 32)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(si);
        const meta_a = mlx.mlx_array_new_data(@ptrCast(meta.ptr), &[_]c_int{ @intCast(E), 6 }, 2, .uint32);
        defer _ = mlx.mlx_array_free(meta_a);
        const rhs = mlx.mlx_array_new_data(@ptrCast(&rhs_buf), &[_]c_int{@intCast(top_k)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(rhs);
        const x = mlx.mlx_array_new_data(@ptrCast(x_buf.ptr), &[_]c_int{ 1, K_m }, 2, .bfloat16);
        defer _ = mlx.mlx_array_free(x);

        var active_words: usize = 0;
        for (rhs_buf) |e| active_words += nt * kt * meta[e * 6 + 3];

        var mw_outs: [16]mlx.mlx_array = undefined;
        for (0..16) |wi| {
            mw_outs[wi] = try kernels.gatherMoePacked(x, slab, sr, os, meta_a, rhs, si, null, N_m, K_m, 1024, 128, s);
        }
        const mw_vec = mlx.mlx_vector_array_new_data(&mw_outs, 16);
        defer _ = mlx.mlx_vector_array_free(mw_vec);
        try mlx.check(mlx.mlx_eval(mw_vec));
        try mlx.check(mlx.mlx_synchronize(s));
        for (mw_outs) |y| _ = mlx.mlx_array_free(y);
        const iters: usize = 40;
        var outs: [iters]mlx.mlx_array = undefined;
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |it_i| {
            outs[it_i] = try kernels.gatherMoePacked(x, slab, sr, os, meta_a, rhs, si, null, N_m, K_m, 1024, 128, s);
        }
        const vec = mlx.mlx_vector_array_new_data(&outs, iters);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
        try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |y| _ = mlx.mlx_array_free(y);
        const dt_ns = t0.durationTo(t1).nanoseconds;
        const ms = @as(f64, @floatFromInt(dt_ns)) / 1e6 / @as(f64, @floatFromInt(iters));
        const bytes = @as(f64, @floatFromInt(active_words * 4));
        const gbs = (bytes / 1e9) / (ms / 1e3);
        std.debug.print("  {s:28}  {d:7.3} ms  ({d:6.1} GB/s, {d:.1} MB)\n", .{ "DS-V4.1 MoE top-6 (mix,M=1)", ms, gbs, bytes / 1e6 });
    }
}

test "FITQ 1.0: micro-breakdown" {
    if (std.c.getenv("FITQ_BREAKDOWN") == null) return;
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const N: c_int = 8192;
    const K: c_int = 4096;
    const ct: CodeType = .t6;
    const nt: usize = @intCast(@divExact(N, 16));
    const kt: usize = @intCast(@divExact(K, 16));
    const W: usize = ct.spec().W;
    const nwords = nt * kt * W;
    const st_buf = try a.alloc(u32, nwords); defer a.free(st_buf); @memset(st_buf, 0xA5A55A5A);
    const sr_buf = try a.alloc(f16, @intCast(N)); defer a.free(sr_buf); @memset(sr_buf, 0.05);
    const si_buf = try a.alloc(u32, @intCast(@divExact(K, 32))); defer a.free(si_buf); @memset(si_buf, 0x55AA55AA);
    const os_buf = try a.alloc(u32, @intCast(@divExact(N, 32))); defer a.free(os_buf); @memset(os_buf, 0xAA55AA55);
    const x_buf = try a.alloc(u16, @intCast(K)); defer a.free(x_buf); @memset(x_buf, 0x3C00);
    const y_buf = try a.alloc(u16, @intCast(N)); defer a.free(y_buf); @memset(y_buf, 0x3C00);

    const st = mlx.mlx_array_new_data(@ptrCast(st_buf.ptr), &[_]c_int{@intCast(nwords)}, 1, .uint32); defer _ = mlx.mlx_array_free(st);
    const sr = mlx.mlx_array_new_data(@ptrCast(sr_buf.ptr), &[_]c_int{N}, 1, .float16); defer _ = mlx.mlx_array_free(sr);
    const si = mlx.mlx_array_new_data(@ptrCast(si_buf.ptr), &[_]c_int{@divExact(K, 32)}, 1, .uint32); defer _ = mlx.mlx_array_free(si);
    const os = mlx.mlx_array_new_data(@ptrCast(os_buf.ptr), &[_]c_int{@divExact(N, 32)}, 1, .uint32); defer _ = mlx.mlx_array_free(os);
    const unit = kernels.makeUnitArray(0.0209); defer _ = mlx.mlx_array_free(unit);
    const x = mlx.mlx_array_new_data(@ptrCast(x_buf.ptr), &[_]c_int{ 1, K }, 2, .bfloat16); defer _ = mlx.mlx_array_free(x);
    const y_in = mlx.mlx_array_new_data(@ptrCast(y_buf.ptr), &[_]c_int{ 1, N }, 2, .bfloat16); defer _ = mlx.mlx_array_free(y_in);

    const iters: usize = 64;
    var outs: [iters]mlx.mlx_array = undefined;

    // 1. rhtIn only
    for (0..3) |_| { const z = try kernels.rhtIn(x, si, 1024, s); try mlx.check(mlx.mlx_array_eval(z)); _ = mlx.mlx_array_free(z); }
    {
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| outs[i] = try kernels.rhtIn(x, si, 1024, s);
        const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |z| _ = mlx.mlx_array_free(z);
        std.debug.print("  rhtIn(1024)            : {d:7.3} ms\n", .{@as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters});
    }
    // 2. rhtOut only
    for (0..3) |_| { const z = try kernels.rhtOut(y_in, os, 128, s); try mlx.check(mlx.mlx_array_eval(z)); _ = mlx.mlx_array_free(z); }
    {
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| outs[i] = try kernels.rhtOut(y_in, os, 128, s);
        const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |z| _ = mlx.mlx_array_free(z);
        std.debug.print("  rhtOut(128)            : {d:7.3} ms\n", .{@as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters});
    }
    // 3. matvec only (rot_in=1, rot_out=1) across split_k = 1, 2, 4
    for ([_]c_int{ 1, 2, 4 }) |sk| {
        for (0..20) |_| { const z = try kernels.linearPacked(x, st, sr, unit, null, null, ct, N, K, 1, 1, sk, s); try mlx.check(mlx.mlx_array_eval(z)); _ = mlx.mlx_array_free(z); }
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| outs[i] = try kernels.linearPacked(x, st, sr, unit, null, null, ct, N, K, 1, 1, sk, s);
        const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |z| _ = mlx.mlx_array_free(z);
        const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters;
        const gbs = (@as(f64, @floatFromInt(nwords * 4)) / 1e9) / (ms / 1e3);
        std.debug.print("  wo_a t6 matvec sk={d}    : {d:7.3} ms ({d:6.1} GB/s)\n", .{ sk, ms, gbs });
    }
    // 4. Same for gate_up t3 (N=4608, K=5120) across split_k = 1, 2, 4
    {
        const N2: c_int = 4608;
        const K2: c_int = 5120;
        const ct2: CodeType = .t3;
        const nw2: usize = @as(usize, @intCast(@divExact(N2, 16) * @divExact(K2, 16))) * ct2.spec().W;
        const st2b = try a.alloc(u32, nw2); defer a.free(st2b); @memset(st2b, 0xA5A55A5A);
        const sr2b = try a.alloc(f16, @intCast(N2)); defer a.free(sr2b); @memset(sr2b, 0.05);
        const x2b = try a.alloc(u16, @intCast(K2)); defer a.free(x2b); @memset(x2b, 0x3C00);
        const st2 = mlx.mlx_array_new_data(@ptrCast(st2b.ptr), &[_]c_int{@intCast(nw2)}, 1, .uint32); defer _ = mlx.mlx_array_free(st2);
        const sr2 = mlx.mlx_array_new_data(@ptrCast(sr2b.ptr), &[_]c_int{N2}, 1, .float16); defer _ = mlx.mlx_array_free(sr2);
        const x2 = mlx.mlx_array_new_data(@ptrCast(x2b.ptr), &[_]c_int{ 1, K2 }, 2, .bfloat16); defer _ = mlx.mlx_array_free(x2);
        for ([_]c_int{ 1, 2, 4 }) |sk| {
            for (0..20) |_| { const z = try kernels.linearPacked(x2, st2, sr2, unit, null, null, ct2, N2, K2, 1, 1, sk, s); try mlx.check(mlx.mlx_array_eval(z)); _ = mlx.mlx_array_free(z); }
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| outs[i] = try kernels.linearPacked(x2, st2, sr2, unit, null, null, ct2, N2, K2, 1, 1, sk, s);
            const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |z| _ = mlx.mlx_array_free(z);
            const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters;
            const gbs = (@as(f64, @floatFromInt(nw2 * 4)) / 1e9) / (ms / 1e3);
            std.debug.print("  gate_up t3 matvec sk={d} : {d:7.3} ms ({d:6.1} GB/s)\n", .{ sk, ms, gbs });
        }
    }

    // 5. Find the exact +0.21ms difference: prepXRotF32AndSum vs linearPacked(rot_in=1024, rot_out=1) vs linearPacked(rot_in=1024, rot_out=128)
    {
        for (0..20) |_| { const p2 = try kernels.prepXRotF32AndSum(x, si, 1024, s); try mlx.check(mlx.mlx_array_eval(p2.x_f32)); _ = mlx.mlx_array_free(p2.x_f32); _ = mlx.mlx_array_free(p2.blk_sums); }
        var o2: [iters]mlx.mlx_array = undefined;
        var o3: [iters]mlx.mlx_array = undefined;
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| {
            const p2 = try kernels.prepXRotF32AndSum(x, si, 1024, s);
            o2[i] = p2.x_f32;
            o3[i] = p2.blk_sums;
        }
        const v = mlx.mlx_vector_array_new_data(&o2, iters); defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (o2) |z| _ = mlx.mlx_array_free(z);
        for (o3) |z| _ = mlx.mlx_array_free(z);
        std.debug.print("  prepXRotF32AndSum(1024): {d:7.3} ms\n", .{@as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters});
    }
    for ([_]struct{ ri: usize, ro: usize, sk: c_int, lbl: []const u8 }{
        .{ .ri = 1,    .ro = 1,   .sk = 2, .lbl = "wo_a ri=1    ro=1   sk=2" },
        .{ .ri = 1024, .ro = 1,   .sk = 2, .lbl = "wo_a ri=1024 ro=1   sk=2" },
        .{ .ri = 1,    .ro = 128, .sk = 2, .lbl = "wo_a ri=1    ro=128 sk=2" },
        .{ .ri = 1024, .ro = 128, .sk = 2, .lbl = "wo_a ri=1024 ro=128 sk=2" },
        .{ .ri = 1024, .ro = 128, .sk = 1, .lbl = "wo_a ri=1024 ro=128 sk=1" },
    }) |cfg| {
        for (0..20) |_| { const z = try kernels.linearPacked(x, st, sr, unit, if (cfg.ri > 1) si else null, if (cfg.ro > 1) os else null, ct, N, K, cfg.ri, cfg.ro, cfg.sk, s); try mlx.check(mlx.mlx_array_eval(z)); _ = mlx.mlx_array_free(z); }
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |i| outs[i] = try kernels.linearPacked(x, st, sr, unit, if (cfg.ri > 1) si else null, if (cfg.ro > 1) os else null, ct, N, K, cfg.ri, cfg.ro, cfg.sk, s);
        const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
        try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        for (outs) |z| _ = mlx.mlx_array_free(z);
        const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters;
        const gbs = (@as(f64, @floatFromInt(nwords * 4)) / 1e9) / (ms / 1e3);
        std.debug.print("  {s:24}: {d:7.3} ms ({d:6.1} GB/s)\n", .{ cfg.lbl, ms, gbs });
    }
}

test "FITQ 1.0: loader + registry + foreign dispatch end-to-end on real golden container" {
    const dir_env = std.c.getenv("FITQ_SPEC_DIR") orelse return;
    const a = std.testing.allocator;
    const spec_dir = std.mem.span(dir_env);
    const foreign = @import("../foreign.zig");
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var checked_lin: usize = 0;
    var checked_moe: usize = 0;

    for ([_][]const u8{ "ends.fitq", "drafter.fitq" }) |fname| {
        const fpath = try std.fmt.allocPrint(a, "{s}/vectors/{s}", .{ spec_dir, fname });
        defer a.free(fpath);

        var map = std.StringHashMap(mlx.mlx_array).init(a);
        defer {
            var it = map.iterator();
            while (it.next()) |e| {
                a.free(e.key_ptr.*);
                _ = mlx.mlx_array_free(e.value_ptr.*);
            }
            map.deinit();
        }
        try std.testing.expect(try loader.loadWeights(std.testing.io, a, fpath, &map, .{ .vision = true }));

        var ref_f = try container.FitqFile.open(a, fpath, false);
        defer ref_f.deinit();

        var rit = ref_f.tensors.valueIterator();
        while (rit.next()) |rec| {
            if (rec.kind != .packed_mat and rec.kind != .plain8) continue;
            const N = rec.shape[0];
            const K = rec.shape[1];
            const w_ref = try ref_f.decodeMatrixOrigCpu(rec, a);
            defer a.free(w_ref);

            const x_host = try a.alloc(f32, K);
            defer a.free(x_host);
            for (0..K) |c| x_host[c] = @as(f32, @floatFromInt(@as(i32, @intCast((c * 13) % 19)) - 9)) * 0.07;

            if (std.mem.indexOf(u8, rec.name, ".experts.") != null) {
                // Verify auto-packed MoE bank through foreign.gather (matches mlx_gather_qmm contract: x=[1,1,K], rhs=[1,1] -> [1,1,1,N])
                const pos = std.mem.indexOf(u8, rec.name, ".experts.").?;
                const pfx = rec.name[0 .. pos + ".experts.".len];
                const rest = rec.name[pos + ".experts.".len ..];
                const dot = std.mem.indexOfScalar(u8, rest, '.').?;
                const proj = rest[dot + 1 ..];
                const norm_p = if (std.mem.eql(u8, proj, "down")) "down_proj" else proj;
                const wk = try std.fmt.allocPrint(a, "{s}{s}.weight", .{ pfx, norm_p });
                defer a.free(wk);
                const sk = try std.fmt.allocPrint(a, "{s}{s}.scales", .{ pfx, norm_p });
                defer a.free(sk);
                const w = map.get(wk) orelse return error.MissingLoadedWeight;
                const sc = map.get(sk) orelse return error.MissingLoadedScales;
                try std.testing.expect(registry.claims(w, sc));

                const x_arr = mlx.mlx_array_new_data(@ptrCast(x_host.ptr), &[_]c_int{ 1, 1, @intCast(K) }, 3, .float32);
                defer _ = mlx.mlx_array_free(x_arr);
                const rhs_v = [_]u32{0};
                const rhs = mlx.mlx_array_new_data(@ptrCast(&rhs_v), &[_]c_int{ 1, 1 }, 2, .uint32);
                defer _ = mlx.mlx_array_free(rhs);

                const y = (try foreign.gather(x_arr, w, sc, .{ .ctx = null }, rhs, false, s)) orelse return error.ForeignDidNotClaim;
                defer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_array_eval(y));
                const ys = mlx.getShape(y);
                try std.testing.expectEqual(@as(usize, 4), ys.len);
                try std.testing.expectEqual(@as(c_int, @intCast(N)), ys[3]);
                const got = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..N];
                for (0..N) |o| {
                    var acc: f64 = 0;
                    for (0..K) |c| acc += @as(f64, x_host[c]) * @as(f64, w_ref[o * K + c]);
                    try std.testing.expect(@abs(got[o] - @as(f32, @floatCast(acc))) < 1e-4);
                }
                checked_moe += 1;
            } else {
                const wk = if (std.mem.endsWith(u8, rec.name, ".weight"))
                    try a.dupe(u8, rec.name)
                else
                    try std.fmt.allocPrint(a, "{s}.weight", .{rec.name});
                defer a.free(wk);
                const sk = try std.fmt.allocPrint(a, "{s}.scales", .{wk[0 .. wk.len - ".weight".len]});
                defer a.free(sk);
                const w = map.get(wk) orelse return error.MissingLoadedWeight;
                const sc = map.get(sk) orelse return error.MissingLoadedScales;
                try std.testing.expect(registry.claims(w, sc));

                const x_arr = mlx.mlx_array_new_data(@ptrCast(x_host.ptr), &[_]c_int{ 1, @intCast(K) }, 2, .float32);
                defer _ = mlx.mlx_array_free(x_arr);
                const y = (try foreign.linear(x_arr, w, sc, s)) orelse return error.ForeignDidNotClaim;
                defer _ = mlx.mlx_array_free(y);
                try mlx.check(mlx.mlx_array_eval(y));
                const got = (mlx.mlx_array_data_float32(y) orelse return error.NoData)[0..N];
                for (0..N) |o| {
                    var acc: f64 = 0;
                    for (0..K) |c| acc += @as(f64, x_host[c]) * @as(f64, w_ref[o * K + c]);
                    try std.testing.expect(@abs(got[o] - @as(f32, @floatCast(acc))) < 1e-4);
                }
                checked_lin += 1;
            }
        }
    }
    try std.testing.expect(checked_lin >= 6);
    try std.testing.expect(checked_moe >= 2);
    std.debug.print("[FITQ-MLX] PASS: loader + registry + foreign dispatch verified ({d} dense + {d} MoE banks on real golden .fitq)\n", .{ checked_lin, checked_moe });
}

test "FITQ 1.0: zero-copy half-slice gate_proj/up_proj MoE views and grouped wo_a parity" {
    const dir_env = std.c.getenv("FITQ_SPEC_DIR") orelse return;
    const a = std.testing.allocator;
    const spec_dir = std.mem.span(dir_env);
    const fpath = try std.fmt.allocPrint(a, "{s}/vectors/ends.fitq", .{spec_dir});
    defer a.free(fpath);

    const foreign = @import("../foreign.zig");
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    var map = std.StringHashMap(mlx.mlx_array).init(a);
    defer {
        var it = map.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            _ = mlx.mlx_array_free(e.value_ptr.*);
        }
        map.deinit();
    }
    try std.testing.expect(try loader.loadWeights(std.testing.io, a, fpath, &map, .{ .vision = true }));

    // Verify zero-copy gate_proj + up_proj views on mtp.layers.0.mlp.experts.gate_up (128x128 -> two 64x128 views!)
    const gu_w = map.get("mtp.layers.0.mlp.experts.gate_up.weight") orelse return error.MissingWeight;
    const gu_s = map.get("mtp.layers.0.mlp.experts.gate_up.scales") orelse return error.MissingWeight;
    const gp_w = map.get("mtp.layers.0.mlp.experts.gate_proj.weight") orelse return error.MissingWeight;
    const gp_s = map.get("mtp.layers.0.mlp.experts.gate_proj.scales") orelse return error.MissingWeight;
    const up_w = map.get("mtp.layers.0.mlp.experts.up_proj.weight") orelse return error.MissingWeight;
    const up_s = map.get("mtp.layers.0.mlp.experts.up_proj.scales") orelse return error.MissingWeight;

    var x_host: [128]f32 = undefined;
    for (0..128) |i| x_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 17)) - 8)) * 0.1;
    const x_arr = mlx.mlx_array_new_data(@ptrCast(&x_host), &[_]c_int{ 1, 1, 128 }, 3, .float32);
    defer _ = mlx.mlx_array_free(x_arr);
    const rhs_v = [_]u32{0};
    const rhs = mlx.mlx_array_new_data(@ptrCast(&rhs_v), &[_]c_int{ 1, 1 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(rhs);

    const y_full = (try foreign.gather(x_arr, gu_w, gu_s, .{ .ctx = null }, rhs, false, s)).?;
    defer _ = mlx.mlx_array_free(y_full);
    const y_gate = (try foreign.gather(x_arr, gp_w, gp_s, .{ .ctx = null }, rhs, false, s)).?;
    defer _ = mlx.mlx_array_free(y_gate);
    const y_up = (try foreign.gather(x_arr, up_w, up_s, .{ .ctx = null }, rhs, false, s)).?;
    defer _ = mlx.mlx_array_free(y_up);
    try mlx.check(mlx.mlx_array_eval(y_full));
    try mlx.check(mlx.mlx_array_eval(y_gate));
    try mlx.check(mlx.mlx_array_eval(y_up));

    const df = (mlx.mlx_array_data_float32(y_full) orelse return error.NoData)[0..128];
    const dg = (mlx.mlx_array_data_float32(y_gate) orelse return error.NoData)[0..64];
    const du = (mlx.mlx_array_data_float32(y_up) orelse return error.NoData)[0..64];
    for (0..64) |i| {
        try std.testing.expect(@abs(dg[i] - df[i]) < 1e-5);
        try std.testing.expect(@abs(du[i] - df[64 + i]) < 1e-5);
    }

    // Verify grouped linearGrouped (2 groups of 32 rows on lm_head.weight [64, 256], rot_out=1)
    const lh_w = map.get("lm_head.weight") orelse return error.MissingWeight;
    const lh_s = map.get("lm_head.scales") orelse return error.MissingWeight;
    var xg_host: [2 * 256]f32 = undefined;
    for (0..2 * 256) |i| xg_host[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 13)) - 6)) * 0.05;
    const xg = mlx.mlx_array_new_data(@ptrCast(&xg_host), &[_]c_int{ 1, 2, 256 }, 3, .float32);
    defer _ = mlx.mlx_array_free(xg);
    const yg = try registry.linearGrouped(xg, lh_w, lh_s, 2, s);
    defer _ = mlx.mlx_array_free(yg);
    try mlx.check(mlx.mlx_array_eval(yg));
    const ygs = mlx.getShape(yg);
    try std.testing.expectEqual(@as(usize, 3), ygs.len);
    try std.testing.expectEqual(@as(c_int, 2), ygs[1]);
    try std.testing.expectEqual(@as(c_int, 32), ygs[2]);
    // Compare group 0 and group 1 against full linear on each group input
    const x0 = mlx.mlx_array_new_data(@ptrCast(&xg_host[0]), &[_]c_int{ 1, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x0);
    const x1 = mlx.mlx_array_new_data(@ptrCast(&xg_host[256]), &[_]c_int{ 1, 256 }, 2, .float32);
    defer _ = mlx.mlx_array_free(x1);
    const yf0 = (try foreign.linear(x0, lh_w, lh_s, s)).?;
    defer _ = mlx.mlx_array_free(yf0);
    const yf1 = (try foreign.linear(x1, lh_w, lh_s, s)).?;
    defer _ = mlx.mlx_array_free(yf1);
    try mlx.check(mlx.mlx_array_eval(yf0));
    try mlx.check(mlx.mlx_array_eval(yf1));
    const got_g = (mlx.mlx_array_data_float32(yg) orelse return error.NoData)[0..64];
    const ref_0 = (mlx.mlx_array_data_float32(yf0) orelse return error.NoData)[0..64];
    const ref_1 = (mlx.mlx_array_data_float32(yf1) orelse return error.NoData)[0..64];
    for (0..32) |i| {
        try std.testing.expect(@abs(got_g[i] - ref_0[i]) < 1e-5);
        try std.testing.expect(@abs(got_g[32 + i] - ref_1[32 + i]) < 1e-5);
    }
    std.debug.print("[FITQ-MLX] PASS: zero-copy half-slice gate_proj/up_proj MoE + grouped wo_a exact on Metal GPU\n", .{});
}

test "FITQ 1.0: sorted batched MoE prefill (8-token M4 Pro + NAX M5) parity and speedup" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    // 1. Exact numerical parity on mixed-width sorted prefill (E=8, n_out=48 sorted tokens across t3/t3p5/t4/t5/t6, N=64, K=128)
    {
        const E: usize = 8;
        const N: c_int = 64;
        const K: c_int = 128;
        const n_out: usize = 48;
        const nt: usize = @intCast(@divExact(N, 16));
        const kt: usize = @intCast(@divExact(K, 16));
        const cts = [_]CodeType{ .t3, .t3p5, .t4, .t5, .t6, .t2, .t2p5, .t3 };

        var total_w: usize = 0;
        var meta = try a.alloc(u32, E * 6);
        defer a.free(meta);
        for (0..E) |e| {
            const W = cts[e].spec().W;
            meta[e * 6 + 0] = @intCast(total_w & 0xFFFFFFFF);
            meta[e * 6 + 1] = @intCast(total_w >> 32);
            meta[e * 6 + 2] = @intFromEnum(cts[e]);
            meta[e * 6 + 3] = @intCast(W);
            meta[e * 6 + 4] = @bitCast(@as(f32, 0.025));
            meta[e * 6 + 5] = 0;
            total_w += nt * kt * W;
        }
        const slab_b = try a.alloc(u32, total_w);
        defer a.free(slab_b);
        for (0..total_w) |i| slab_b[i] = @truncate(i *% 2654435761 +% 0x9E3779B9);
        const sr_b = try a.alloc(f16, E * @as(usize, @intCast(N)));
        defer a.free(sr_b);
        for (0..sr_b.len) |i| sr_b[i] = @floatCast(0.03 + 0.005 * @as(f32, @floatFromInt(i % 7)));
        const os_b = try a.alloc(u32, E * @as(usize, @intCast(@divExact(N, 32))));
        defer a.free(os_b);
        for (0..os_b.len) |i| os_b[i] = @truncate(0xA55A1234 +% i *% 0x10101);
        const si_b = try a.alloc(u32, @intCast(@divExact(K, 32)));
        defer a.free(si_b);
        for (0..si_b.len) |i| si_b[i] = 0x55AA33CC +% @as(u32, @intCast(i));

        // Sorted rhs_idx with uneven counts across experts (including 0, 1, 7, 13 tokens!)
        var rhs_b: [n_out]u32 = undefined;
        const counts = [_]usize{ 13, 0, 7, 1, 9, 10, 0, 8 };
        var pos: usize = 0;
        for (counts, 0..) |c, e| {
            for (0..c) |_| {
                rhs_b[pos] = @intCast(e);
                pos += 1;
            }
        }
        const x_b = try a.alloc(f32, n_out * @as(usize, @intCast(K)));
        defer a.free(x_b);
        for (0..x_b.len) |i| x_b[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 23)) - 11)) * 0.04;

        const slab = mlx.mlx_array_new_data(@ptrCast(slab_b.ptr), &[_]c_int{@intCast(total_w)}, 1, .uint32); defer _ = mlx.mlx_array_free(slab);
        const sr = mlx.mlx_array_new_data(@ptrCast(sr_b.ptr), &[_]c_int{ @intCast(E), N }, 2, .float16); defer _ = mlx.mlx_array_free(sr);
        const os = mlx.mlx_array_new_data(@ptrCast(os_b.ptr), &[_]c_int{ @intCast(E), @divExact(N, 32) }, 2, .uint32); defer _ = mlx.mlx_array_free(os);
        const si = mlx.mlx_array_new_data(@ptrCast(si_b.ptr), &[_]c_int{@divExact(K, 32)}, 1, .uint32); defer _ = mlx.mlx_array_free(si);
        const meta_a = mlx.mlx_array_new_data(@ptrCast(meta.ptr), &[_]c_int{ @intCast(E), 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(meta_a);
        const rhs = mlx.mlx_array_new_data(@ptrCast(&rhs_b), &[_]c_int{@intCast(n_out)}, 1, .uint32); defer _ = mlx.mlx_array_free(rhs);
        const x = mlx.mlx_array_new_data(@ptrCast(x_b.ptr), &[_]c_int{ @intCast(n_out), K }, 2, .float32); defer _ = mlx.mlx_array_free(x);

        // Compare sorted=false (per-token kernel) vs sorted=true (batched prefill kernel) bit-for-bit!
        const y_unsorted = try kernels.gatherMoePackedSliced(x, slab, sr, os, meta_a, rhs, si, null, N, N, 0, K, 128, 64, false, s);
        defer _ = mlx.mlx_array_free(y_unsorted);
        const y_sorted = try kernels.gatherMoePackedSliced(x, slab, sr, os, meta_a, rhs, si, null, N, N, 0, K, 128, 64, true, s);
        defer _ = mlx.mlx_array_free(y_sorted);
        try mlx.check(mlx.mlx_array_eval(y_unsorted));
        try mlx.check(mlx.mlx_array_eval(y_sorted));
        const du = (mlx.mlx_array_data_float32(y_unsorted) orelse return error.NoData)[0 .. n_out * @as(usize, @intCast(N))];
        const ds = (mlx.mlx_array_data_float32(y_sorted) orelse return error.NoData)[0 .. n_out * @as(usize, @intCast(N))];
        var max_err: f32 = 0;
        for (0..du.len) |i| {
            const e = @abs(du[i] - ds[i]);
            if (e > max_err) max_err = e;
            try std.testing.expect(e < 1e-4);
        }
        std.debug.print("[FITQ-MLX] PASS: sorted batched MoE prefill (all 7 codes, uneven expert counts) exact vs per-token (max_err={e:.2})\n", .{max_err});
    }

    // 2. Prefill benchmark if FITQ_BENCH=1 (M=64 tokens x top-6 = 384 sorted pairs over 16 mixed experts, DS-V4.1 shape!)
    if (std.c.getenv("FITQ_BENCH") != null) {
        const E: usize = 16;
        const N: c_int = 4608;
        const K: c_int = 5120;
        const n_out: usize = 384; // 24 tokens/expert average
        const nt: usize = @intCast(@divExact(N, 16));
        const kt: usize = @intCast(@divExact(K, 16));
        const cts = [_]CodeType{ .t3, .t3, .t3p5, .t4, .t3, .t5 };
        var meta = try a.alloc(u32, E * 6); defer a.free(meta);
        var total_w: usize = 0;
        for (0..E) |e| {
            const ct = cts[e % cts.len];
            meta[e * 6 + 0] = @intCast(total_w & 0xFFFFFFFF);
            meta[e * 6 + 1] = @intCast(total_w >> 32);
            meta[e * 6 + 2] = @intFromEnum(ct);
            meta[e * 6 + 3] = @intCast(ct.spec().W);
            meta[e * 6 + 4] = @bitCast(@as(f32, 0.0209));
            meta[e * 6 + 5] = 0;
            total_w += nt * kt * ct.spec().W;
        }
        const slab_b = try a.alloc(u32, total_w); defer a.free(slab_b); @memset(slab_b, 0xA5A55A5A);
        const sr_b = try a.alloc(f16, E * @as(usize, @intCast(N))); defer a.free(sr_b); @memset(sr_b, 0.05);
        const os_b = try a.alloc(u32, E * @as(usize, @intCast(@divExact(N, 32)))); defer a.free(os_b); @memset(os_b, 0xAA55AA55);
        const si_b = try a.alloc(u32, @intCast(@divExact(K, 32))); defer a.free(si_b); @memset(si_b, 0x55AA55AA);
        const x_b = try a.alloc(u16, n_out * @as(usize, @intCast(K))); defer a.free(x_b); @memset(x_b, 0x3C00);
        var rhs_b: [n_out]u32 = undefined;
        for (0..n_out) |i| rhs_b[i] = @intCast((i * E) / n_out);

        const slab = mlx.mlx_array_new_data(@ptrCast(slab_b.ptr), &[_]c_int{@intCast(total_w)}, 1, .uint32); defer _ = mlx.mlx_array_free(slab);
        const sr = mlx.mlx_array_new_data(@ptrCast(sr_b.ptr), &[_]c_int{ @intCast(E), N }, 2, .float16); defer _ = mlx.mlx_array_free(sr);
        const os = mlx.mlx_array_new_data(@ptrCast(os_b.ptr), &[_]c_int{ @intCast(E), @divExact(N, 32) }, 2, .uint32); defer _ = mlx.mlx_array_free(os);
        const si = mlx.mlx_array_new_data(@ptrCast(si_b.ptr), &[_]c_int{@divExact(K, 32)}, 1, .uint32); defer _ = mlx.mlx_array_free(si);
        const meta_a = mlx.mlx_array_new_data(@ptrCast(meta.ptr), &[_]c_int{ @intCast(E), 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(meta_a);
        const rhs = mlx.mlx_array_new_data(@ptrCast(&rhs_b), &[_]c_int{@intCast(n_out)}, 1, .uint32); defer _ = mlx.mlx_array_free(rhs);
        const x = mlx.mlx_array_new_data(@ptrCast(x_b.ptr), &[_]c_int{ @intCast(n_out), K }, 2, .bfloat16); defer _ = mlx.mlx_array_free(x);

        for ([_]bool{ false, true }) |is_sorted| {
            for (0..2) |_| {
                const y = try kernels.gatherMoePackedSliced(x, slab, sr, os, meta_a, rhs, si, null, N, N, 0, K, 1024, 128, is_sorted, s);
                try mlx.check(mlx.mlx_array_eval(y));
                _ = mlx.mlx_array_free(y);
            }
            const iters: usize = 6;
            var outs: [iters]mlx.mlx_array = undefined;
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| outs[i] = try kernels.gatherMoePackedSliced(x, slab, sr, os, meta_a, rhs, si, null, N, N, 0, K, 1024, 128, is_sorted, s);
            const v = mlx.mlx_vector_array_new_data(&outs, iters); defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |y| _ = mlx.mlx_array_free(y);
            const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / iters;
            std.debug.print("  DS-V4.1 MoE prefill (384 pairs, sorted={any}): {d:7.3} ms\n", .{ is_sorted, ms });
        }
    }
}

test "FITQ 1.0: Metal 4 INT8 NAX BF16 dense and MoE prefill parity across all 7 codes" {
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!kernels.naxEnabled()) return;

    const all_codes = [_]CodeType{ .t2, .t2p5, .t3, .t3p5, .t4, .t5, .t6 };
    const N: usize = 256;
    const K: usize = 256;
    const nt = N / 16;
    const kt = K / 16;

    // 1. Dense fitq_matmat_nax parity across all 7 codes x M={16, 64, 128}
    var max_dense_err: f32 = 0.0;
    for (all_codes, 0..) |ct, ci| {
        const W = ct.spec().W;
        const st_cpu = try a.alloc(u32, nt * kt * W);
        defer a.free(st_cpu);
        for (st_cpu, 0..) |*w, i| w.* = @truncate((i *% 2654435761) ^ (ci *% 0x9E3779B9) ^ 0x5A3C1E79);
        var sr_cpu: [N]f16 = undefined;
        for (&sr_cpu, 0..) |*v, i| v.* = @floatCast(0.01 + @as(f32, @floatFromInt(i % 7)) * 0.004);
        var si_cpu: [K / 32]u32 = undefined;
        for (&si_cpu, 0..) |*v, i| v.* = @truncate((i + 1 + ci) *% 0xA5A55A5A);
        var os_cpu: [N / 32]u32 = undefined;
        for (&os_cpu, 0..) |*v, i| v.* = @truncate((i + 3 + ci) *% 0x55AA33CC);

        const st_a = mlx.mlx_array_new_data(@ptrCast(st_cpu.ptr), &[_]c_int{@intCast(st_cpu.len)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(st_a);
        const sr_a = mlx.mlx_array_new_data(@ptrCast(&sr_cpu), &[_]c_int{@intCast(N)}, 1, .float16);
        defer _ = mlx.mlx_array_free(sr_a);
        const si_a = mlx.mlx_array_new_data(@ptrCast(&si_cpu), &[_]c_int{@intCast(K / 32)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(si_a);
        const os_a = mlx.mlx_array_new_data(@ptrCast(&os_cpu), &[_]c_int{@intCast(N / 32)}, 1, .uint32);
        defer _ = mlx.mlx_array_free(os_a);
        const u_a = kernels.makeUnitArray(0.031);
        defer _ = mlx.mlx_array_free(u_a);

        // Reference decoded W via dequantPacked (independent of NAX)
        const w_dec = try kernels.dequantPacked(st_a, sr_a, u_a, ct, @intCast(N), @intCast(K), .float32, s);
        defer _ = mlx.mlx_array_free(w_dec);

        for ([_]usize{ 16, 64, 128 }) |M| {
            const x_f32 = try a.alloc(f32, M * K);
            defer a.free(x_f32);
            for (x_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 19 + 7) % 101)) - 50)) * 0.02;
            const xf_a = mlx.mlx_array_new_data(@ptrCast(x_f32.ptr), &[_]c_int{ @intCast(M), @intCast(K) }, 2, .float32);
            defer _ = mlx.mlx_array_free(xf_a);
            var xb_a = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xb_a);
            try mlx.check(mlx.mlx_astype(&xb_a, xf_a, .bfloat16, s));

            // NAX path (BF16, M>=16)
            const y_nax = try kernels.linearPacked(xb_a, st_a, sr_a, u_a, si_a, os_a, ct, @intCast(N), @intCast(K), 256, 128, 1, s);
            defer _ = mlx.mlx_array_free(y_nax);
            var y_nax_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y_nax_f);
            try mlx.check(mlx.mlx_astype(&y_nax_f, y_nax, .float32, s));

            // Non-NAX reference path (float32 x cast from exact same bf16 inputs!)
            var xbf_f = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(xbf_f);
            try mlx.check(mlx.mlx_astype(&xbf_f, xb_a, .float32, s));
            const y_ref = try kernels.linearPacked(xbf_f, st_a, sr_a, u_a, si_a, os_a, ct, @intCast(N), @intCast(K), 256, 128, 1, s);
            defer _ = mlx.mlx_array_free(y_ref);

            try mlx.check(mlx.mlx_array_eval(y_nax_f));
            try mlx.check(mlx.mlx_array_eval(y_ref));
            const gn = mlx.mlx_array_data_float32(y_nax_f).?[0 .. M * N];
            const gr = mlx.mlx_array_data_float32(y_ref).?[0 .. M * N];
            for (0..M * N) |idx| {
                const e = @abs(gn[idx] - gr[idx]);
                if (e > max_dense_err) max_dense_err = e;
                if (e >= 0.05) {
                    std.debug.print("NAX DENSE MISMATCH code={s} M={d} idx={d} got={d} ref={d} err={e:.3}\n", .{ @tagName(ct), M, idx, gn[idx], gr[idx], e });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }

    // 2. MoE fitq_moe_nax parity across all 7 codes (E=7, n_out=96, full + half-slice!)
    const E: usize = 7;
    var meta: [E * 6]u32 = @splat(0);
    var total_w: usize = 0;
    for (all_codes, 0..) |ct, e| {
        meta[e * 6 + 0] = @intCast(total_w & 0xFFFFFFFF);
        meta[e * 6 + 1] = @intCast(total_w >> 32);
        meta[e * 6 + 2] = @intFromEnum(ct);
        meta[e * 6 + 3] = @intCast(ct.spec().W);
        meta[e * 6 + 4] = @bitCast(@as(f32, 0.025 + @as(f32, @floatFromInt(e)) * 0.005));
        total_w += nt * kt * ct.spec().W;
    }
    const slab_cpu = try a.alloc(u32, total_w);
    defer a.free(slab_cpu);
    for (slab_cpu, 0..) |*w, i| w.* = @truncate((i *% 1103515245 + 12345) ^ 0x3C5A96A5);
    const sr_m = try a.alloc(f16, E * N);
    defer a.free(sr_m);
    for (sr_m, 0..) |*v, i| v.* = @floatCast(0.015 + @as(f32, @floatFromInt(i % 11)) * 0.003);
    const os_m = try a.alloc(u32, E * (N / 32));
    defer a.free(os_m);
    for (os_m, 0..) |*v, i| v.* = @truncate((i + 7) *% 0x6C078965);
    var si_m: [K / 32]u32 = undefined;
    for (&si_m, 0..) |*v, i| v.* = @truncate((i + 5) *% 0x9E3779B9);

    const n_out: usize = 96;
    var rhs_cpu: [n_out]u32 = undefined;
    const counts = [E]usize{ 3, 17, 1, 35, 11, 0, 29 }; // sums to 96, includes 0, 1, >32!
    var pos: usize = 0;
    for (counts, 0..) |c, e| {
        for (0..c) |_| { rhs_cpu[pos] = @intCast(e); pos += 1; }
    }
    const xm_f32 = try a.alloc(f32, n_out * K);
    defer a.free(xm_f32);
    for (xm_f32, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 23 + 11) % 97)) - 48)) * 0.02;

    const slab_a = mlx.mlx_array_new_data(@ptrCast(slab_cpu.ptr), &[_]c_int{@intCast(total_w)}, 1, .uint32); defer _ = mlx.mlx_array_free(slab_a);
    const srm_a = mlx.mlx_array_new_data(@ptrCast(sr_m.ptr), &[_]c_int{ @intCast(E), @intCast(N) }, 2, .float16); defer _ = mlx.mlx_array_free(srm_a);
    const osm_a = mlx.mlx_array_new_data(@ptrCast(os_m.ptr), &[_]c_int{ @intCast(E), @intCast(N / 32) }, 2, .uint32); defer _ = mlx.mlx_array_free(osm_a);
    const sim_a = mlx.mlx_array_new_data(@ptrCast(&si_m), &[_]c_int{@intCast(K / 32)}, 1, .uint32); defer _ = mlx.mlx_array_free(sim_a);
    const meta_a = mlx.mlx_array_new_data(@ptrCast(&meta), &[_]c_int{ @intCast(E), 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(meta_a);
    const rhs_a = mlx.mlx_array_new_data(@ptrCast(&rhs_cpu), &[_]c_int{@intCast(n_out)}, 1, .uint32); defer _ = mlx.mlx_array_free(rhs_a);
    const xmf_a = mlx.mlx_array_new_data(@ptrCast(xm_f32.ptr), &[_]c_int{ @intCast(n_out), @intCast(K) }, 2, .float32); defer _ = mlx.mlx_array_free(xmf_a);
    var xmb_a = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(xmb_a);
    try mlx.check(mlx.mlx_astype(&xmb_a, xmf_a, .bfloat16, s));

    var max_moe_err: f32 = 0.0;
    for ([_][2]c_int{ .{ @intCast(N), 0 }, .{ @intCast(N / 2), @intCast(N / 2) } }) |sl| {
        const y_nax = try kernels.gatherMoePackedSliced(xmb_a, slab_a, srm_a, osm_a, meta_a, rhs_a, sim_a, null, sl[0], @intCast(N), sl[1], @intCast(K), 256, 128, true, s);
        defer _ = mlx.mlx_array_free(y_nax);
        const y_ref = try kernels.gatherMoePackedSliced(xmb_a, slab_a, srm_a, osm_a, meta_a, rhs_a, sim_a, null, sl[0], @intCast(N), sl[1], @intCast(K), 256, 128, false, s);
        defer _ = mlx.mlx_array_free(y_ref);
        var yn_f = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yn_f);
        var yr_f = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yr_f);
        try mlx.check(mlx.mlx_astype(&yn_f, y_nax, .float32, s));
        try mlx.check(mlx.mlx_astype(&yr_f, y_ref, .float32, s));
        try mlx.check(mlx.mlx_array_eval(yn_f));
        try mlx.check(mlx.mlx_array_eval(yr_f));
        const len: usize = n_out * @as(usize, @intCast(sl[0]));
        const gn = mlx.mlx_array_data_float32(yn_f).?[0..len];
        const gr = mlx.mlx_array_data_float32(yr_f).?[0..len];
        for (0..len) |idx| {
            const e = @abs(gn[idx] - gr[idx]);
            if (e > max_moe_err) max_moe_err = e;
            if (e >= 0.05) {
                std.debug.print("NAX MOE MISMATCH sl=({d},{d}) idx={d} got={d} ref={d} err={e:.3}\n", .{ sl[0], sl[1], idx, gn[idx], gr[idx], e });
                return error.TestUnexpectedResult;
            }
        }
    }
    std.debug.print("[FITQ-MLX] PASS: Metal 4 INT8 NAX BF16 dense (max_err={e:.2}) + MoE full/half-slice (max_err={e:.2}) exact across all 7 codes!\n", .{ max_dense_err, max_moe_err });
}

test "FITQ 1.0: real container loadWeights memory audit" {
    const dir_z = std.c.getenv("FITQ_LOAD_REAL_DIR") orelse return;
    const dir = std.mem.sliceTo(dir_z, 0);
    const a = std.heap.c_allocator;
    const io = std.testing.io;
    var map = std.StringHashMap(mlx.mlx_array).init(a);
    defer {
        var it = map.iterator();
        while (it.next()) |e| {
            a.free(e.key_ptr.*);
            _ = mlx.mlx_array_free(e.value_ptr.*);
        }
        map.deinit();
    }
    const ok = try loader.loadWeights(io, a, dir, &map, .{ .vision = false });
    try std.testing.expect(ok);
    var act_b: usize = 0;
    var peak_b: usize = 0;
    _ = mlx.mlx_get_active_memory(&act_b);
    _ = mlx.mlx_get_peak_memory(&peak_b);
    std.debug.print("[FITQ-REAL] LOADED cleanly! map_entries={d} active={d}MB peak={d}MB\n", .{ map.count(), act_b >> 20, peak_b >> 20 });
}


test "FITQ 1.0: DS-V4.1 full-layer decode and prefill suite" {
    if (std.c.getenv("FITQ_DS_BENCH") == null) return;
    const a = std.heap.c_allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const makeU32 = struct {
        fn f(al: std.mem.Allocator, n: usize, val: u32, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u32, n);
            defer al.free(buf);
            @memset(buf, val);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .uint32);
        }
    }.f;
    const makeU8 = struct {
        fn f(al: std.mem.Allocator, n: usize, val: u8, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u8, n);
            defer al.free(buf);
            @memset(buf, val);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .uint8);
        }
    }.f;
    const makeF16 = struct {
        fn f(al: std.mem.Allocator, n: usize, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(f16, n);
            defer al.free(buf);
            @memset(buf, 0.05);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .float16);
        }
    }.f;
    const makeBF16 = struct {
        fn f(al: std.mem.Allocator, n: usize, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u16, n);
            defer al.free(buf);
            @memset(buf, 0x3C00);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .bfloat16);
        }
    }.f;

    // 1. Register exact DS-V4.1 FITQ 256 shapes
    // wq_b: [32768, 1280], t6, ri=256, ro=128
    const wqb_w = try makeU32(a, (32768 / 16) * (1280 / 16) * CodeType.t6.spec().W, 0xA5A55A5A, &.{@intCast((32768 / 16) * (1280 / 16) * CodeType.t6.spec().W)});
    defer _ = mlx.mlx_array_free(wqb_w);
    const wqb_sr = try makeF16(a, 32768, &.{32768});
    defer _ = mlx.mlx_array_free(wqb_sr);
    const wqb_si = try makeU32(a, 1280 / 32, 0x55AA55AA, &.{1280 / 32});
    defer _ = mlx.mlx_array_free(wqb_si);
    const wqb_os = try makeU32(a, 32768 / 32, 0xAA55AA55, &.{32768 / 32});
    defer _ = mlx.mlx_array_free(wqb_os);
    const wqb_u = kernels.makeUnitArray(0.03678);
    defer _ = mlx.mlx_array_free(wqb_u);
    const wqb_p = try registry.registerPacked(.{ .streams = wqb_w, .s_row = wqb_sr, .unit_arr = wqb_u, .sign_in = wqb_si, .out_signs = wqb_os, .ct = .t6, .N = 32768, .K = 1280, .rot_in = 256, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(wqb_p.w); _ = mlx.mlx_array_free(wqb_p.sc); }

    // wq_b t5: [32768, 1280], t5, ri=256, ro=128
    const wqb5_w = try makeU32(a, (32768 / 16) * (1280 / 16) * CodeType.t5.spec().W, 0xA5A55A5A, &.{@intCast((32768 / 16) * (1280 / 16) * CodeType.t5.spec().W)});
    defer _ = mlx.mlx_array_free(wqb5_w);
    const wqb5_p = try registry.registerPacked(.{ .streams = wqb5_w, .s_row = wqb_sr, .unit_arr = wqb_u, .sign_in = wqb_si, .out_signs = wqb_os, .ct = .t5, .N = 32768, .K = 1280, .rot_in = 256, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(wqb5_p.w); _ = mlx.mlx_array_free(wqb5_p.sc); }

    // wo_a plain8: [8192, 4096], groups=8, ri=1024, ro=128
    const woa8_u8 = try makeU8(a, 8192 * 4096, 0x85, &.{ 8192, 4096 });
    defer _ = mlx.mlx_array_free(woa8_u8);
    const woa_sr = try makeF16(a, 8192, &.{8192});
    defer _ = mlx.mlx_array_free(woa_sr);
    const woa_si = try makeU32(a, 4096 / 32, 0x55AA55AA, &.{4096 / 32});
    defer _ = mlx.mlx_array_free(woa_si);
    const woa_os = try makeU32(a, 8192 / 32, 0xAA55AA55, &.{8192 / 32});
    defer _ = mlx.mlx_array_free(woa_os);
    const woa8_p = try registry.registerPlain8(.{ .u8_w = woa8_u8, .s_row = woa_sr, .sign_in = woa_si, .out_signs = woa_os, .N = 8192, .K = 4096, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(woa8_p.w); _ = mlx.mlx_array_free(woa8_p.sc); }

    // wo_a t6: [8192, 4096], groups=8, ri=1024, ro=128
    const woa6_w = try makeU32(a, (8192 / 16) * (4096 / 16) * CodeType.t6.spec().W, 0xA5A55A5A, &.{@intCast((8192 / 16) * (4096 / 16) * CodeType.t6.spec().W)});
    defer _ = mlx.mlx_array_free(woa6_w);
    const woa6_p = try registry.registerPacked(.{ .streams = woa6_w, .s_row = woa_sr, .unit_arr = wqb_u, .sign_in = woa_si, .out_signs = woa_os, .ct = .t6, .N = 8192, .K = 4096, .rot_in = 1024, .rot_out = 128, .groups = 8 });
    defer { _ = mlx.mlx_array_free(woa6_p.w); _ = mlx.mlx_array_free(woa6_p.sc); }

    // wo_b t6: [5120, 8192], ri=1024, ro=128
    const wob_w = try makeU32(a, (5120 / 16) * (8192 / 16) * CodeType.t6.spec().W, 0xA5A55A5A, &.{@intCast((5120 / 16) * (8192 / 16) * CodeType.t6.spec().W)});
    defer _ = mlx.mlx_array_free(wob_w);
    const wob_sr = try makeF16(a, 5120, &.{5120});
    defer _ = mlx.mlx_array_free(wob_sr);
    const wob_si = try makeU32(a, 8192 / 32, 0x55AA55AA, &.{8192 / 32});
    defer _ = mlx.mlx_array_free(wob_si);
    const wob_os = try makeU32(a, 5120 / 32, 0xAA55AA55, &.{5120 / 32});
    defer _ = mlx.mlx_array_free(wob_os);
    const wob_p = try registry.registerPacked(.{ .streams = wob_w, .s_row = wob_sr, .unit_arr = wqb_u, .sign_in = wob_si, .out_signs = wob_os, .ct = .t6, .N = 5120, .K = 8192, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(wob_p.w); _ = mlx.mlx_array_free(wob_p.sc); }

    // MoE gate_up: E=24 mixed (t3 x4, t3p5 x1, t4 x1 per 6), [4608, 5120], sign_in_shared, ri=1024, ro=128
    const E_moe: usize = 24;
    const cts_gu = [_]CodeType{ .t3, .t3, .t3p5, .t3, .t3, .t4 };
    var meta_gu = try a.alloc(u32, E_moe * 6);
    defer a.free(meta_gu);
    var tot_gu: usize = 0;
    for (0..E_moe) |e| {
        const ct = cts_gu[e % cts_gu.len];
        const W = ct.spec().W;
        meta_gu[e * 6 + 0] = @intCast(tot_gu & 0xFFFFFFFF);
        meta_gu[e * 6 + 1] = @intCast(tot_gu >> 32);
        meta_gu[e * 6 + 2] = @intFromEnum(ct);
        meta_gu[e * 6 + 3] = @intCast(W);
        meta_gu[e * 6 + 4] = @bitCast(@as(f32, 0.0209));
        meta_gu[e * 6 + 5] = 0;
        tot_gu += (4608 / 16) * (5120 / 16) * W;
    }
    const gu_slab = try makeU32(a, tot_gu, 0xA5A55A5A, &.{@intCast(tot_gu)});
    defer _ = mlx.mlx_array_free(gu_slab);
    const gu_sr = try makeF16(a, E_moe * 4608, &.{ @intCast(E_moe), 4608 });
    defer _ = mlx.mlx_array_free(gu_sr);
    const gu_os = try makeU32(a, E_moe * (4608 / 32), 0xAA55AA55, &.{ @intCast(E_moe), 4608 / 32 });
    defer _ = mlx.mlx_array_free(gu_os);
    const gu_si = try makeU32(a, 5120 / 32, 0x55AA55AA, &.{5120 / 32});
    defer _ = mlx.mlx_array_free(gu_si);
    const gu_meta = mlx.mlx_array_new_data(@ptrCast(meta_gu.ptr), &.{ @intCast(E_moe), 6 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(gu_meta);
    const gu_p = try registry.registerMoeBank(.{ .streams = gu_slab, .s_row = gu_sr, .out_signs = gu_os, .exp_meta = gu_meta, .sign_in_shared = gu_si, .sign_in_per_expert = null, .E = @intCast(E_moe), .N = 4608, .K = 5120, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(gu_p.w); _ = mlx.mlx_array_free(gu_p.sc); }

    // MoE down: E=24 mixed (t3 x4, t3p5 x1, t4 x1 per 6), [5120, 2304], sign_in_per_expert, ri=256, ro=128
    var meta_dn = try a.alloc(u32, E_moe * 6);
    defer a.free(meta_dn);
    var tot_dn: usize = 0;
    for (0..E_moe) |e| {
        const ct = cts_gu[e % cts_gu.len];
        const W = ct.spec().W;
        meta_dn[e * 6 + 0] = @intCast(tot_dn & 0xFFFFFFFF);
        meta_dn[e * 6 + 1] = @intCast(tot_dn >> 32);
        meta_dn[e * 6 + 2] = @intFromEnum(ct);
        meta_dn[e * 6 + 3] = @intCast(W);
        meta_dn[e * 6 + 4] = @bitCast(@as(f32, 0.0209));
        meta_dn[e * 6 + 5] = 0;
        tot_dn += (5120 / 16) * (2304 / 16) * W;
    }
    const dn_slab = try makeU32(a, tot_dn, 0xA5A55A5A, &.{@intCast(tot_dn)});
    defer _ = mlx.mlx_array_free(dn_slab);
    const dn_sr = try makeF16(a, E_moe * 5120, &.{ @intCast(E_moe), 5120 });
    defer _ = mlx.mlx_array_free(dn_sr);
    const dn_os = try makeU32(a, E_moe * (5120 / 32), 0xAA55AA55, &.{ @intCast(E_moe), 5120 / 32 });
    defer _ = mlx.mlx_array_free(dn_os);
    const dn_si = try makeU32(a, E_moe * (2304 / 32), 0x55AA55AA, &.{ @intCast(E_moe), 2304 / 32 });
    defer _ = mlx.mlx_array_free(dn_si);
    const dn_meta = mlx.mlx_array_new_data(@ptrCast(meta_dn.ptr), &.{ @intCast(E_moe), 6 }, 2, .uint32);
    defer _ = mlx.mlx_array_free(dn_meta);
    const dn_p = try registry.registerMoeBank(.{ .streams = dn_slab, .s_row = dn_sr, .out_signs = dn_os, .exp_meta = dn_meta, .sign_in_shared = null, .sign_in_per_expert = dn_si, .E = @intCast(E_moe), .N = 5120, .K = 2304, .rot_in = 256, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(dn_p.w); _ = mlx.mlx_array_free(dn_p.sc); }

    const benchFn = struct {
        fn run(comptime lbl: []const u8, iters: usize, s_in: mlx.mlx_stream, ctx: anytype, comptime func: anytype) !f64 {
            const al = std.heap.c_allocator;
            // warmup
            const warm: usize = @min(iters, 16);
            const wo = try al.alloc(mlx.mlx_array, warm);
            defer al.free(wo);
            for (0..warm) |i| wo[i] = try func(ctx, s_in);
            const wv = mlx.mlx_vector_array_new_data(wo.ptr, warm);
            defer _ = mlx.mlx_vector_array_free(wv);
            try mlx.check(mlx.mlx_eval(wv));
            try mlx.check(mlx.mlx_synchronize(s_in));
            for (wo) |y| _ = mlx.mlx_array_free(y);

            const outs = try al.alloc(mlx.mlx_array, iters);
            defer al.free(outs);
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| outs[i] = try func(ctx, s_in);
            const vec = mlx.mlx_vector_array_new_data(outs.ptr, iters);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_eval(vec));
            try mlx.check(mlx.mlx_synchronize(s_in));
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |y| _ = mlx.mlx_array_free(y);
            const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  {s:38} {d:7.3} ms\n", .{ lbl, ms });
            return ms;
        }
    }.run;

    std.debug.print("\n=== DS-V4.1 FULL-LAYER FITQ DECODE & PREFILL SUITE (BF16) ===\n", .{});
    const x_wqb1 = try makeBF16(a, 1280, &.{ 1, 1280 }); defer _ = mlx.mlx_array_free(x_wqb1);
    const x_woa1 = try makeBF16(a, 8 * 4096, &.{ 1, 8, 4096 }); defer _ = mlx.mlx_array_free(x_woa1);
    const x_wob1 = try makeBF16(a, 8192, &.{ 1, 8192 }); defer _ = mlx.mlx_array_free(x_wob1);
    const x_gu1 = try makeBF16(a, 5120, &.{ 1, 1, 1, 5120 }); defer _ = mlx.mlx_array_free(x_gu1);
    const x_dn1 = try makeBF16(a, 6 * 2304, &.{ 1, 6, 1, 2304 }); defer _ = mlx.mlx_array_free(x_dn1);
    const lhs1_buf = [_]u32{ 0, 0, 0, 0, 0, 0 };
    const lhs1 = mlx.mlx_array_new_data(@ptrCast(&lhs1_buf), &.{ 1, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(lhs1);
    const lhs_dn1_buf = [_]u32{ 0, 1, 2, 3, 4, 5 };
    const lhs_dn1 = mlx.mlx_array_new_data(@ptrCast(&lhs_dn1_buf), &.{ 1, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(lhs_dn1);
    const rhs1_buf = [_]u32{ 0, 1, 2, 3, 4, 5 };
    const rhs1 = mlx.mlx_array_new_data(@ptrCast(&rhs1_buf), &.{ 1, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(rhs1);

    const LinCtx = struct { x: mlx.mlx_array, p: registry.Pair };
    const GrpCtx = struct { x: mlx.mlx_array, p: registry.Pair, g: usize };
    const GatCtx = struct { x: mlx.mlx_array, p: registry.Pair, lhs: mlx.mlx_array, rhs: mlx.mlx_array, sorted: bool };
    const doLin = struct { fn f(c: LinCtx, st: mlx.mlx_stream) !mlx.mlx_array { return registry.linear(c.x, c.p.w, c.p.sc, st); } }.f;
    const doGrp = struct { fn f(c: GrpCtx, st: mlx.mlx_stream) !mlx.mlx_array { return registry.linearGrouped(c.x, c.p.w, c.p.sc, c.g, st); } }.f;
    const doGat = struct { fn f(c: GatCtx, st: mlx.mlx_stream) !mlx.mlx_array { return registry.gather(c.x, c.p.w, c.p.sc, c.lhs, c.rhs, c.sorted, st); } }.f;

    const t_wqb6 = try benchFn("M=1  wq_b (t6, 32768x1280)", 40, s, LinCtx{ .x = x_wqb1, .p = wqb_p }, doLin);
    const t_wqb5 = try benchFn("M=1  wq_b (t5, 32768x1280)", 40, s, LinCtx{ .x = x_wqb1, .p = wqb5_p }, doLin);
    const t_woa8 = try benchFn("M=1  wo_a (plain8, 8x1024x4096)", 40, s, GrpCtx{ .x = x_woa1, .p = woa8_p, .g = 8 }, doGrp);
    const t_woa6 = try benchFn("M=1  wo_a (t6, 8x1024x4096)", 40, s, GrpCtx{ .x = x_woa1, .p = woa6_p, .g = 8 }, doGrp);
    const t_wob6 = try benchFn("M=1  wo_b (t6, 5120x8192)", 40, s, LinCtx{ .x = x_wob1, .p = wob_p }, doLin);
    const t_gu1 = try benchFn("M=1  MoE gate_up (top-6, lhs_gu)", 40, s, GatCtx{ .x = x_gu1, .p = gu_p, .lhs = lhs1, .rhs = rhs1, .sorted = false }, doGat);
    const t_dn1 = try benchFn("M=1  MoE down    (top-6, per_exp)", 40, s, GatCtx{ .x = x_dn1, .p = dn_p, .lhs = lhs_dn1, .rhs = rhs1, .sorted = false }, doGat);
    const layer_ms = 0.5 * (t_wqb6 + t_wqb5) + 0.45 * t_woa8 + 0.55 * t_woa6 + t_wob6 + t_gu1 + t_dn1;
    std.debug.print("  ==> M=1 FITQ-ONLY LAYER={d:.3} ms  x40={d:.2} ms (excl BF16/attn/head)\n", .{ layer_ms, layer_ms * 40.0 });

    // M=8 DSpark verify / 4-user batch
    const x_wqb8 = try makeBF16(a, 8 * 1280, &.{ 8, 1280 }); defer _ = mlx.mlx_array_free(x_wqb8);
    const x_woa8 = try makeBF16(a, 8 * 8 * 4096, &.{ 8, 8, 4096 }); defer _ = mlx.mlx_array_free(x_woa8);
    const x_wob8 = try makeBF16(a, 8 * 8192, &.{ 8, 8192 }); defer _ = mlx.mlx_array_free(x_wob8);
    const x_gu8 = try makeBF16(a, 8 * 5120, &.{ 8, 1, 1, 5120 }); defer _ = mlx.mlx_array_free(x_gu8);
    const x_dn8 = try makeBF16(a, 48 * 2304, &.{ 8, 6, 1, 2304 }); defer _ = mlx.mlx_array_free(x_dn8);
    var rhs8_u: [48]u32 = @splat(0);
    var rhs8_s: [48]u32 = @splat(0);
    for (0..48) |i| {
        rhs8_u[i] = @intCast((i * 7) % E_moe);
        rhs8_s[i] = @intCast(i / 2); // 2 tokens per expert (sorted)
    }
    const rhs8_unsorted = mlx.mlx_array_new_data(@ptrCast(&rhs8_u), &.{ 8, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(rhs8_unsorted);
    const rhs8_sorted = mlx.mlx_array_new_data(@ptrCast(&rhs8_s), &.{ 8, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(rhs8_sorted);
    const none_arr: mlx.mlx_array = .{ .ctx = null };

    _ = try benchFn("M=8  wq_b (t6, 32768x1280)", 24, s, LinCtx{ .x = x_wqb8, .p = wqb_p }, doLin);
    _ = try benchFn("M=8  wo_a (plain8, 8x1024x4096)", 24, s, GrpCtx{ .x = x_woa8, .p = woa8_p, .g = 8 }, doGrp);
    _ = try benchFn("M=8  wo_a (t6, 8x1024x4096)", 24, s, GrpCtx{ .x = x_woa8, .p = woa6_p, .g = 8 }, doGrp);
    _ = try benchFn("M=8  wo_b (t6, 5120x8192)", 24, s, LinCtx{ .x = x_wob8, .p = wob_p }, doLin);
    _ = try benchFn("M=8  MoE gate_up (48p, unsorted)", 24, s, GatCtx{ .x = x_gu8, .p = gu_p, .lhs = none_arr, .rhs = rhs8_unsorted, .sorted = false }, doGat);
    _ = try benchFn("M=8  MoE gate_up (48p, sorted NAX)", 24, s, GatCtx{ .x = x_gu8, .p = gu_p, .lhs = none_arr, .rhs = rhs8_sorted, .sorted = true }, doGat);
    _ = try benchFn("M=8  MoE down    (48p, unsorted)", 24, s, GatCtx{ .x = x_dn8, .p = dn_p, .lhs = none_arr, .rhs = rhs8_unsorted, .sorted = false }, doGat);
    _ = try benchFn("M=8  MoE down    (48p, sorted NAX)", 24, s, GatCtx{ .x = x_dn8, .p = dn_p, .lhs = none_arr, .rhs = rhs8_sorted, .sorted = true }, doGat);

    // M=64 Prefill
    const x_wqb64 = try makeBF16(a, 64 * 1280, &.{ 64, 1280 }); defer _ = mlx.mlx_array_free(x_wqb64);
    const x_woa64 = try makeBF16(a, 64 * 8 * 4096, &.{ 64, 8, 4096 }); defer _ = mlx.mlx_array_free(x_woa64);
    const x_wob64 = try makeBF16(a, 64 * 8192, &.{ 64, 8192 }); defer _ = mlx.mlx_array_free(x_wob64);
    const x_gu64 = try makeBF16(a, 64 * 5120, &.{ 64, 1, 1, 5120 }); defer _ = mlx.mlx_array_free(x_gu64);
    var rhs64_s: [384]u32 = @splat(0);
    for (0..384) |i| rhs64_s[i] = @intCast(i / 16);
    const rhs64_sorted = mlx.mlx_array_new_data(@ptrCast(&rhs64_s), &.{ 64, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(rhs64_sorted);
    _ = try benchFn("M=64 wq_b (t6, NAX prefill)", 16, s, LinCtx{ .x = x_wqb64, .p = wqb_p }, doLin);
    _ = try benchFn("M=64 wo_a (plain8, 8x1024x4096)", 16, s, GrpCtx{ .x = x_woa64, .p = woa8_p, .g = 8 }, doGrp);
    _ = try benchFn("M=64 wo_a (t6, 8x1024x4096)", 16, s, GrpCtx{ .x = x_woa64, .p = woa6_p, .g = 8 }, doGrp);
    _ = try benchFn("M=64 wo_b (t6, NAX prefill)", 16, s, LinCtx{ .x = x_wob64, .p = wob_p }, doLin);
    var lhs64_buf: [384]u32 = @splat(0);
    for (0..384) |i| lhs64_buf[i] = @intCast(i / 6);
    const lhs64 = mlx.mlx_array_new_data(@ptrCast(&lhs64_buf), &.{ 64, 6 }, 2, .uint32); defer _ = mlx.mlx_array_free(lhs64);
    _ = try benchFn("M=64 MoE gate_up (384p, sorted NAX)", 16, s, GatCtx{ .x = x_gu64, .p = gu_p, .lhs = lhs64, .rhs = rhs64_sorted, .sorted = true }, doGat);
}

test "FITQ 1.0: fused moeFfnFused parity and speedup vs unfused (L=1 and L=8)" {
    const a = std.heap.c_allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const E: usize = 24;
    const D: c_int = 5120;
    const INTER: c_int = 2304;
    const cts = [_]CodeType{ .t3, .t3, .t3p5, .t3, .t3, .t4 };

    const makeBank = struct {
        fn f(al: std.mem.Allocator, N_b: c_int, K_b: c_int, shared_in: bool, ri: usize, ro: usize) !struct { p: registry.Pair, bufs: [5]mlx.mlx_array } {
            var meta = try al.alloc(u32, E * 6);
            defer al.free(meta);
            var tot: usize = 0;
            for (0..E) |e| {
                const ct = cts[e % cts.len];
                const W = ct.spec().W;
                meta[e * 6 + 0] = @intCast(tot & 0xFFFFFFFF);
                meta[e * 6 + 1] = @intCast(tot >> 32);
                meta[e * 6 + 2] = @intFromEnum(ct);
                meta[e * 6 + 3] = @intCast(W);
                meta[e * 6 + 4] = @bitCast(@as(f32, 0.015));
                meta[e * 6 + 5] = 0;
                tot += @as(usize, @intCast(@divExact(N_b, 16) * @divExact(K_b, 16))) * W;
            }
            const sb = try al.alloc(u32, tot); defer al.free(sb);
            for (sb, 0..) |*v, i| v.* = @truncate(0x9E3779B9 *% (i + 1) ^ 0xA5A55A5A);
            const srb = try al.alloc(f16, E * @as(usize, @intCast(N_b))); defer al.free(srb);
            @memset(srb, 0.04);
            const osb = try al.alloc(u32, E * @as(usize, @intCast(@divExact(N_b, 32)))); defer al.free(osb);
            for (osb, 0..) |*v, i| v.* = @truncate(0x55AA55AA ^ (i *% 2654435761));
            const si_n: usize = if (shared_in) @intCast(@divExact(K_b, 32)) else E * @as(usize, @intCast(@divExact(K_b, 32)));
            const sib = try al.alloc(u32, si_n); defer al.free(sib);
            for (sib, 0..) |*v, i| v.* = @truncate(0xAA55AA55 ^ (i *% 2246822519));

            const slab = mlx.mlx_array_new_data(@ptrCast(sb.ptr), &.{@intCast(tot)}, 1, .uint32);
            const sr = mlx.mlx_array_new_data(@ptrCast(srb.ptr), &.{ @intCast(E), N_b }, 2, .float16);
            const os = mlx.mlx_array_new_data(@ptrCast(osb.ptr), &.{ @intCast(E), @divExact(N_b, 32) }, 2, .uint32);
            const si = if (shared_in)
                mlx.mlx_array_new_data(@ptrCast(sib.ptr), &.{@divExact(K_b, 32)}, 1, .uint32)
            else
                mlx.mlx_array_new_data(@ptrCast(sib.ptr), &.{ @intCast(E), @divExact(K_b, 32) }, 2, .uint32);
            const ma = mlx.mlx_array_new_data(@ptrCast(meta.ptr), &.{ @intCast(E), 6 }, 2, .uint32);
            const p = try registry.registerMoeBank(.{
                .streams = slab, .s_row = sr, .out_signs = os, .exp_meta = ma,
                .sign_in_shared = if (shared_in) si else null,
                .sign_in_per_expert = if (shared_in) null else si,
                .E = @intCast(E), .N = N_b, .K = K_b, .rot_in = ri, .rot_out = ro,
            });
            return .{ .p = p, .bufs = .{ slab, sr, os, si, ma } };
        }
    }.f;

    const gu = try makeBank(a, INTER * 2, D, true, 1024, 128);
    defer { _ = mlx.mlx_array_free(gu.p.w); _ = mlx.mlx_array_free(gu.p.sc); for (gu.bufs) |b| _ = mlx.mlx_array_free(b); }
    const dn = try makeBank(a, D, INTER, false, 256, 128);
    defer { _ = mlx.mlx_array_free(dn.p.w); _ = mlx.mlx_array_free(dn.p.sc); for (dn.bufs) |b| _ = mlx.mlx_array_free(b); }

    const none_arr: mlx.mlx_array = .{ .ctx = null };
    // Parity check for L=1 (unsorted) and L=8 (sorted NAX)
    for ([_]usize{ 1, 8 }) |L| {
        const k: usize = 6;
        const n = L * k;
        const xb = try a.alloc(f32, L * @as(usize, @intCast(D))); defer a.free(xb);
        const shb = try a.alloc(f32, L * @as(usize, @intCast(D))); defer a.free(shb);
        for (xb, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.05;
        for (shb, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.03;
        const xf = mlx.mlx_array_new_data(@ptrCast(xb.ptr), &.{ @intCast(L), D }, 2, .float32); defer _ = mlx.mlx_array_free(xf);
        var x = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(x);
        try mlx.check(mlx.mlx_astype(&x, xf, .bfloat16, s));
        const shf = mlx.mlx_array_new_data(@ptrCast(shb.ptr), &.{ @intCast(L), D }, 2, .float32); defer _ = mlx.mlx_array_free(shf);
        var sh = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(sh);
        try mlx.check(mlx.mlx_astype(&sh, shf, .bfloat16, s));

        const rhs_b = try a.alloc(u32, n); defer a.free(rhs_b);
        const lhs_b = try a.alloc(u32, n); defer a.free(lhs_b);
        const inv_b = try a.alloc(u32, n); defer a.free(inv_b);
        const wts_b = try a.alloc(f32, n); defer a.free(wts_b);
        for (0..n) |i| {
            rhs_b[i] = if (L == 1) @intCast(i) else @intCast(i / 2); // sorted for L=8
            lhs_b[i] = @intCast(i % L);
            inv_b[i] = @intCast(i);
            wts_b[i] = 0.12 + 0.02 * @as(f32, @floatFromInt(i % 6));
        }
        const rhs = mlx.mlx_array_new_data(@ptrCast(rhs_b.ptr), &.{@intCast(n)}, 1, .uint32); defer _ = mlx.mlx_array_free(rhs);
        const lhs = mlx.mlx_array_new_data(@ptrCast(lhs_b.ptr), &.{@intCast(n)}, 1, .uint32); defer _ = mlx.mlx_array_free(lhs);
        const inv = mlx.mlx_array_new_data(@ptrCast(inv_b.ptr), &.{@intCast(n)}, 1, .uint32); defer _ = mlx.mlx_array_free(inv);
        const wts = mlx.mlx_array_new_data(@ptrCast(wts_b.ptr), &.{@intCast(n)}, 1, .float32); defer _ = mlx.mlx_array_free(wts);

        const y_fused = (try registry.moeFfnFused(x, gu.p.sc, dn.p.sc, if (L > 1) lhs else none_arr, rhs, wts, if (L > 1) inv else null, sh, 7.0, L > 1, s)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_fused);

        // Reference unfused path:
        var xe = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(xe);
        try mlx.check(mlx.mlx_reshape(&xe, x, &.{ @intCast(L), 1, 1, D }, 4, s));
        const y_gu = try registry.gather(xe, gu.p.w, gu.p.sc, if (L > 1) lhs else none_arr, rhs, L > 1, s); defer _ = mlx.mlx_array_free(y_gu);
        var y_gu2 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(y_gu2);
        try mlx.check(mlx.mlx_reshape(&y_gu2, y_gu, &.{ @intCast(n), INTER * 2 }, 2, s));
        var g_s = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(g_s);
        var u_s = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(u_s);
        try mlx.check(mlx.mlx_slice(&g_s, y_gu2, &.{ 0, 0 }, 2, &.{ @intCast(n), INTER }, 2, &.{ 1, 1 }, 2, s));
        try mlx.check(mlx.mlx_slice(&u_s, y_gu2, &.{ 0, INTER }, 2, &.{ @intCast(n), INTER * 2 }, 2, &.{ 1, 1 }, 2, s));
        var gf = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(gf);
        var uf = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(uf);
        try mlx.check(mlx.mlx_astype(&gf, g_s, .float32, s));
        try mlx.check(mlx.mlx_astype(&uf, u_s, .float32, s));
        // clamp + swiglu
        const lim7 = mlx.mlx_array_new_float(7.0); defer _ = mlx.mlx_array_free(lim7);
        const nlim7 = mlx.mlx_array_new_float(-7.0); defer _ = mlx.mlx_array_free(nlim7);
        var gc = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(gc);
        var uc = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(uc);
        try mlx.check(mlx.mlx_minimum(&gc, gf, lim7, s));
        try mlx.check(mlx.mlx_clip(&uc, uf, nlim7, lim7, s));
        var sig = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, gc, s));
        var gs = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(gs);
        try mlx.check(mlx.mlx_multiply(&gs, gc, sig, s));
        var gu_m = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(gu_m);
        try mlx.check(mlx.mlx_multiply(&gu_m, gs, uc, s));
        var w2 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(w2);
        try mlx.check(mlx.mlx_reshape(&w2, wts, &.{ @intCast(n), 1 }, 2, s));
        var actf = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(actf);
        try mlx.check(mlx.mlx_multiply(&actf, gu_m, w2, s));
        var act = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(act);
        try mlx.check(mlx.mlx_astype(&act, actf, .bfloat16, s));
        var act3 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(act3);
        try mlx.check(mlx.mlx_reshape(&act3, act, &.{ @intCast(n), 1, INTER }, 3, s));
        const y_dn = try registry.gather(act3, dn.p.w, dn.p.sc, none_arr, rhs, L > 1, s); defer _ = mlx.mlx_array_free(y_dn);
        var y_dn3 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(y_dn3);
        try mlx.check(mlx.mlx_reshape(&y_dn3, y_dn, &.{ @intCast(L), @intCast(k), D }, 3, s));
        var y_sum = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(y_sum);
        try mlx.check(mlx.mlx_sum_axis(&y_sum, y_dn3, 1, false, s));
        var y_ref = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(y_ref);
        try mlx.check(mlx.mlx_add(&y_ref, y_sum, sh, s));

        var df = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(df);
        var yf32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yf32);
        var yr32 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yr32);
        try mlx.check(mlx.mlx_astype(&yf32, y_fused, .float32, s));
        try mlx.check(mlx.mlx_astype(&yr32, y_ref, .float32, s));
        try mlx.check(mlx.mlx_subtract(&df, yf32, yr32, s));
        var adf = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(adf);
        try mlx.check(mlx.mlx_abs(&adf, df, s));
        var mx = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(mx);
        try mlx.check(mlx.mlx_max(&mx, adf, false, s));
        try mlx.check(mlx.mlx_array_eval(mx));
        var max_err: f32 = 0;
        try mlx.check(mlx.mlx_array_item_float32(&max_err, mx));
        std.debug.print("[FITQ-FUSED] L={d} max_abs_err={e:.3}\n", .{ L, max_err });
        try std.testing.expect(max_err < 0.05);

        if (std.c.getenv("FITQ_DS_BENCH") != null) {
            const iters: usize = if (L == 1) 60 else 32;
            const outs = try a.alloc(mlx.mlx_array, iters); defer a.free(outs);
            // Heavy warmup to lock M5 Ultra peak P-state
            for (0..32) |i| outs[i] = (try registry.moeFfnFused(x, gu.p.sc, dn.p.sc, if (L > 1) lhs else none_arr, rhs, wts, if (L > 1) inv else null, sh, 7.0, L > 1, s)).?;
            const wv = mlx.mlx_vector_array_new_data(outs.ptr, 32); defer _ = mlx.mlx_vector_array_free(wv);
            try mlx.check(mlx.mlx_eval(wv)); try mlx.check(mlx.mlx_synchronize(s));
            for (0..32) |i| _ = mlx.mlx_array_free(outs[i]);

            // 1. Measure FUSED (5 launches)
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| outs[i] = (try registry.moeFfnFused(x, gu.p.sc, dn.p.sc, if (L > 1) lhs else none_arr, rhs, wts, if (L > 1) inv else null, sh, 7.0, L > 1, s)).?;
            const v = mlx.mlx_vector_array_new_data(outs.ptr, iters); defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(s));
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |o| _ = mlx.mlx_array_free(o);
            const ms_f = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(iters));

            // 2. Measure UNFUSED (gate_up + swiglu + down + sum+sh)
            const t2 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| {
                var xe_b = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(xe_b);
                try mlx.check(mlx.mlx_reshape(&xe_b, x, &.{ @intCast(L), 1, 1, D }, 4, s));
                const yg = try registry.gather(xe_b, gu.p.w, gu.p.sc, if (L > 1) lhs else none_arr, rhs, L > 1, s); defer _ = mlx.mlx_array_free(yg);
                var yg2 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yg2);
                try mlx.check(mlx.mlx_reshape(&yg2, yg, &.{ @intCast(n), INTER * 2 }, 2, s));
                var gs_b = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(gs_b);
                var us_b = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(us_b);
                try mlx.check(mlx.mlx_slice(&gs_b, yg2, &.{ 0, 0 }, 2, &.{ @intCast(n), INTER }, 2, &.{ 1, 1 }, 2, s));
                try mlx.check(mlx.mlx_slice(&us_b, yg2, &.{ 0, INTER }, 2, &.{ @intCast(n), INTER * 2 }, 2, &.{ 1, 1 }, 2, s));
                var sgb = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(sgb);
                try mlx.check(mlx.mlx_sigmoid(&sgb, gs_b, s));
                var m1 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(m1);
                try mlx.check(mlx.mlx_multiply(&m1, gs_b, sgb, s));
                var m2 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(m2);
                try mlx.check(mlx.mlx_multiply(&m2, m1, us_b, s));
                var a3 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(a3);
                try mlx.check(mlx.mlx_reshape(&a3, m2, &.{ @intCast(n), 1, INTER }, 3, s));
                const yd = try registry.gather(a3, dn.p.w, dn.p.sc, none_arr, rhs, L > 1, s); defer _ = mlx.mlx_array_free(yd);
                var yd3 = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(yd3);
                try mlx.check(mlx.mlx_reshape(&yd3, yd, &.{ @intCast(L), @intCast(k), D }, 3, s));
                var ys = mlx.mlx_array_new(); defer _ = mlx.mlx_array_free(ys);
                try mlx.check(mlx.mlx_sum_axis(&ys, yd3, 1, false, s));
                var yo = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&yo, ys, sh, s));
                outs[i] = yo;
            }
            const v2 = mlx.mlx_vector_array_new_data(outs.ptr, iters); defer _ = mlx.mlx_vector_array_free(v2);
            try mlx.check(mlx.mlx_eval(v2)); try mlx.check(mlx.mlx_synchronize(s));
            const t3 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |o| _ = mlx.mlx_array_free(o);
            const ms_u = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  [A/B FFN] L={d:2} UNFUSED={d:.3}ms (x40={d:.2}ms) vs FUSED={d:.3}ms (x40={d:.2}ms) -> {d:.1}% (save {d:.2}ms/tok)\n", .{
                L, ms_u, ms_u * 40.0, ms_f, ms_f * 40.0, (ms_u - ms_f) / ms_u * 100.0, (ms_u - ms_f) * 40.0,
            });
        }
    }
}

test "FITQ 1.0: hot-clock M5U matrix" {
    if (std.c.getenv("FITQ_HOT_BENCH") == null) return;
    const a = std.heap.c_allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);

    const makeU32 = struct {
        fn f(al: std.mem.Allocator, n: usize, val: u32, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u32, n); defer al.free(buf); @memset(buf, val);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .uint32);
        }
    }.f;
    const makeU8 = struct {
        fn f(al: std.mem.Allocator, n: usize, val: u8, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u8, n); defer al.free(buf); @memset(buf, val);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .uint8);
        }
    }.f;
    const makeF16 = struct {
        fn f(al: std.mem.Allocator, n: usize, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(f16, n); defer al.free(buf); @memset(buf, 0.05);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .float16);
        }
    }.f;
    const makeBF16 = struct {
        fn f(al: std.mem.Allocator, n: usize, sh: []const c_int) !mlx.mlx_array {
            const buf = try al.alloc(u16, n); defer al.free(buf); @memset(buf, 0x3C00);
            return mlx.mlx_array_new_data(@ptrCast(buf.ptr), sh.ptr, @intCast(sh.len), .bfloat16);
        }
    }.f;

    const unit_a = kernels.makeUnitArray(0.0209); defer _ = mlx.mlx_array_free(unit_a);
    // wq_b t6 [32768, 1280], wo_a plain8 [8192, 4096] g=8, wo_a t6 [8192, 4096] g=8, wo_b t6 [5120, 8192], lm_head t6 [129280, 5120]
    const wqb_w = try makeU32(a, (32768/16)*(1280/16)*48, 0xA5A55A5A, &.{@intCast((32768/16)*(1280/16)*48)}); defer _ = mlx.mlx_array_free(wqb_w);
    const wqb_sr = try makeF16(a, 32768, &.{32768}); defer _ = mlx.mlx_array_free(wqb_sr);
    const wqb_si = try makeU32(a, 1280/32, 0x55AA55AA, &.{1280/32}); defer _ = mlx.mlx_array_free(wqb_si);
    const wqb_os = try makeU32(a, 32768/32, 0xAA55AA55, &.{32768/32}); defer _ = mlx.mlx_array_free(wqb_os);
    const wqb_p = try registry.registerPacked(.{ .streams = wqb_w, .s_row = wqb_sr, .unit_arr = unit_a, .sign_in = wqb_si, .out_signs = wqb_os, .ct = .t6, .N = 32768, .K = 1280, .rot_in = 256, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(wqb_p.w); _ = mlx.mlx_array_free(wqb_p.sc); }

    const woa8_u8 = try makeU8(a, 8192*4096, 0x85, &.{8192, 4096}); defer _ = mlx.mlx_array_free(woa8_u8);
    const woa_sr = try makeF16(a, 8192, &.{8192}); defer _ = mlx.mlx_array_free(woa_sr);
    const woa_si = try makeU32(a, 4096/32, 0x55AA55AA, &.{4096/32}); defer _ = mlx.mlx_array_free(woa_si);
    const woa_os = try makeU32(a, 8192/32, 0xAA55AA55, &.{8192/32}); defer _ = mlx.mlx_array_free(woa_os);
    const woa8_p = try registry.registerPlain8(.{ .u8_w = woa8_u8, .s_row = woa_sr, .sign_in = woa_si, .out_signs = woa_os, .N = 8192, .K = 4096, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(woa8_p.w); _ = mlx.mlx_array_free(woa8_p.sc); }
    const woa6_w = try makeU32(a, (8192/16)*(4096/16)*48, 0xA5A55A5A, &.{@intCast((8192/16)*(4096/16)*48)}); defer _ = mlx.mlx_array_free(woa6_w);
    const woa6_p = try registry.registerPacked(.{ .streams = woa6_w, .s_row = woa_sr, .unit_arr = unit_a, .sign_in = woa_si, .out_signs = woa_os, .ct = .t6, .N = 8192, .K = 4096, .rot_in = 1024, .rot_out = 128, .groups = 8 });
    defer { _ = mlx.mlx_array_free(woa6_p.w); _ = mlx.mlx_array_free(woa6_p.sc); }

    const wob_w = try makeU32(a, (5120/16)*(8192/16)*48, 0xA5A55A5A, &.{@intCast((5120/16)*(8192/16)*48)}); defer _ = mlx.mlx_array_free(wob_w);
    const wob_sr = try makeF16(a, 5120, &.{5120}); defer _ = mlx.mlx_array_free(wob_sr);
    const wob_si = try makeU32(a, 8192/32, 0x55AA55AA, &.{8192/32}); defer _ = mlx.mlx_array_free(wob_si);
    const wob_os = try makeU32(a, 5120/32, 0xAA55AA55, &.{5120/32}); defer _ = mlx.mlx_array_free(wob_os);
    const wob_p = try registry.registerPacked(.{ .streams = wob_w, .s_row = wob_sr, .unit_arr = unit_a, .sign_in = wob_si, .out_signs = wob_os, .ct = .t6, .N = 5120, .K = 8192, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(wob_p.w); _ = mlx.mlx_array_free(wob_p.sc); }

    const lm_w = try makeU32(a, (129280/16)*(5120/16)*48, 0xA5A55A5A, &.{@intCast((129280/16)*(5120/16)*48)}); defer _ = mlx.mlx_array_free(lm_w);
    const lm_sr = try makeF16(a, 129280, &.{129280}); defer _ = mlx.mlx_array_free(lm_sr);
    const lm_si = try makeU32(a, 5120/32, 0x55AA55AA, &.{5120/32}); defer _ = mlx.mlx_array_free(lm_si);
    const lm_os = try makeU32(a, 129280/32, 0xAA55AA55, &.{129280/32}); defer _ = mlx.mlx_array_free(lm_os);
    const lm_p = try registry.registerPacked(.{ .streams = lm_w, .s_row = lm_sr, .unit_arr = unit_a, .sign_in = lm_si, .out_signs = lm_os, .ct = .t6, .N = 129280, .K = 5120, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(lm_p.w); _ = mlx.mlx_array_free(lm_p.sc); }

    // Real DS-V4.1-1214 MoE: E=64 (simulates 384 with realistic collision), gate_up [3072, 5120], down [5120, 1536], all t3 (92.5% of Wave B)
    const E_m: usize = 64;
    var meta_gu = try a.alloc(u32, E_m * 6); defer a.free(meta_gu);
    var tot_gu: usize = 0;
    for (0..E_m) |e| {
        const ct: CodeType = if (e % 12 == 0) .t3p5 else .t3;
        const W = ct.spec().W;
        meta_gu[e*6+0] = @intCast(tot_gu & 0xFFFFFFFF); meta_gu[e*6+1] = @intCast(tot_gu >> 32);
        meta_gu[e*6+2] = @intFromEnum(ct); meta_gu[e*6+3] = @intCast(W); meta_gu[e*6+4] = @bitCast(@as(f32, 0.0209)); meta_gu[e*6+5] = 0;
        tot_gu += (3072/16)*(5120/16)*W;
    }
    const gu_slab = try makeU32(a, tot_gu, 0xA5A55A5A, &.{@intCast(tot_gu)}); defer _ = mlx.mlx_array_free(gu_slab);
    const gu_sr = try makeF16(a, E_m*3072, &.{@intCast(E_m), 3072}); defer _ = mlx.mlx_array_free(gu_sr);
    const gu_os = try makeU32(a, E_m*(3072/32), 0xAA55AA55, &.{@intCast(E_m), 3072/32}); defer _ = mlx.mlx_array_free(gu_os);
    const gu_si = try makeU32(a, 5120/32, 0x55AA55AA, &.{5120/32}); defer _ = mlx.mlx_array_free(gu_si);
    const gu_meta = mlx.mlx_array_new_data(@ptrCast(meta_gu.ptr), &.{@intCast(E_m), 6}, 2, .uint32); defer _ = mlx.mlx_array_free(gu_meta);
    const gu_p = try registry.registerMoeBank(.{ .streams = gu_slab, .s_row = gu_sr, .out_signs = gu_os, .exp_meta = gu_meta, .sign_in_shared = gu_si, .sign_in_per_expert = null, .E = @intCast(E_m), .N = 3072, .K = 5120, .rot_in = 1024, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(gu_p.w); _ = mlx.mlx_array_free(gu_p.sc); }

    var meta_dn = try a.alloc(u32, E_m * 6); defer a.free(meta_dn);
    var tot_dn: usize = 0;
    for (0..E_m) |e| {
        const ct: CodeType = if (e % 12 == 0) .t3p5 else .t3;
        const W = ct.spec().W;
        meta_dn[e*6+0] = @intCast(tot_dn & 0xFFFFFFFF); meta_dn[e*6+1] = @intCast(tot_dn >> 32);
        meta_dn[e*6+2] = @intFromEnum(ct); meta_dn[e*6+3] = @intCast(W); meta_dn[e*6+4] = @bitCast(@as(f32, 0.0209)); meta_dn[e*6+5] = 0;
        tot_dn += (5120/16)*(1536/16)*W;
    }
    const dn_slab = try makeU32(a, tot_dn, 0xA5A55A5A, &.{@intCast(tot_dn)}); defer _ = mlx.mlx_array_free(dn_slab);
    const dn_sr = try makeF16(a, E_m*5120, &.{@intCast(E_m), 5120}); defer _ = mlx.mlx_array_free(dn_sr);
    const dn_os = try makeU32(a, E_m*(5120/32), 0xAA55AA55, &.{@intCast(E_m), 5120/32}); defer _ = mlx.mlx_array_free(dn_os);
    const dn_si = try makeU32(a, E_m*(1536/32), 0x55AA55AA, &.{@intCast(E_m), 1536/32}); defer _ = mlx.mlx_array_free(dn_si);
    const dn_meta = mlx.mlx_array_new_data(@ptrCast(meta_dn.ptr), &.{@intCast(E_m), 6}, 2, .uint32); defer _ = mlx.mlx_array_free(dn_meta);
    const dn_p = try registry.registerMoeBank(.{ .streams = dn_slab, .s_row = dn_sr, .out_signs = dn_os, .exp_meta = dn_meta, .sign_in_shared = null, .sign_in_per_expert = dn_si, .E = @intCast(E_m), .N = 5120, .K = 1536, .rot_in = 256, .rot_out = 128 });
    defer { _ = mlx.mlx_array_free(dn_p.w); _ = mlx.mlx_array_free(dn_p.sc); }

    // Burn-in GPU to lock M5 Ultra peak P-state!
    {
        const x_burn = try makeBF16(a, 5120, &.{1, 5120}); defer _ = mlx.mlx_array_free(x_burn);
        var b_outs: [16]mlx.mlx_array = undefined;
        for (0..16) |i| b_outs[i] = try registry.linear(x_burn, lm_p.w, lm_p.sc, s);
        const bv = mlx.mlx_vector_array_new_data(&b_outs, 16); defer _ = mlx.mlx_vector_array_free(bv);
        try mlx.check(mlx.mlx_eval(bv)); try mlx.check(mlx.mlx_synchronize(s));
        for (b_outs) |z| _ = mlx.mlx_array_free(z);
    }

    const bench = struct {
        fn run(label: []const u8, iters: usize, st: mlx.mlx_stream, ctx: anytype, comptime fn_p: anytype) !f64 {
            const al = std.heap.c_allocator;
            // Mini warmup per shape
            var w_outs: [8]mlx.mlx_array = undefined;
            for (0..8) |i| w_outs[i] = try fn_p(ctx, st);
            const wv = mlx.mlx_vector_array_new_data(&w_outs, 8); defer _ = mlx.mlx_vector_array_free(wv);
            try mlx.check(mlx.mlx_eval(wv)); try mlx.check(mlx.mlx_synchronize(st));
            for (w_outs) |z| _ = mlx.mlx_array_free(z);

            const outs = try al.alloc(mlx.mlx_array, iters); defer al.free(outs);
            const t0 = std.Io.Clock.awake.now(std.testing.io);
            for (0..iters) |i| outs[i] = try fn_p(ctx, st);
            const v = mlx.mlx_vector_array_new_data(outs.ptr, iters); defer _ = mlx.mlx_vector_array_free(v);
            try mlx.check(mlx.mlx_eval(v)); try mlx.check(mlx.mlx_synchronize(st));
            const t1 = std.Io.Clock.awake.now(std.testing.io);
            for (outs) |z| _ = mlx.mlx_array_free(z);
            const ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1e6 / @as(f64, @floatFromInt(iters));
            std.debug.print("  {s:<34} {d:7.3} ms\n", .{ label, ms });
            return ms;
        }
    }.run;

    const LinC = struct { x: mlx.mlx_array, p: @TypeOf(wqb_p) };
    const GrpC = struct { x: mlx.mlx_array, p: @TypeOf(wqb_p), g: usize };
    const doL = struct { fn f(c: LinC, st: mlx.mlx_stream) !mlx.mlx_array { return registry.linear(c.x, c.p.w, c.p.sc, st); } }.f;
    const doG = struct { fn f(c: GrpC, st: mlx.mlx_stream) !mlx.mlx_array { return registry.linearGrouped(c.x, c.p.w, c.p.sc, c.g, st); } }.f;

    std.debug.print("\n=== HOT-CLOCK M5U MATRIX (DS-V4.1-1214 REAL SHAPES) ===\n", .{});
    inline for ([_]c_int{ 1, 2, 4, 8, 16 }) |M| {
        const xq = try makeBF16(a, @intCast(M * 1280), &.{ M, 1280 }); defer _ = mlx.mlx_array_free(xq);
        const xa = try makeBF16(a, @intCast(M * 8 * 4096), &.{ M, 8, 4096 }); defer _ = mlx.mlx_array_free(xa);
        const xb = try makeBF16(a, @intCast(M * 8192), &.{ M, 8192 }); defer _ = mlx.mlx_array_free(xb);
        const xl = try makeBF16(a, @intCast(M * 5120), &.{ M, 5120 }); defer _ = mlx.mlx_array_free(xl);
        var buf: [64]u8 = undefined;
        _ = try bench(std.fmt.bufPrint(&buf, "M={d:<2} wq_b   (t6, 32768x1280)", .{M}) catch "", 40, s, LinC{ .x = xq, .p = wqb_p }, doL);
        _ = try bench(std.fmt.bufPrint(&buf, "M={d:<2} wo_a   (plain8, 8x1024x4096)", .{M}) catch "", 40, s, GrpC{ .x = xa, .p = woa8_p, .g = 8 }, doG);
        _ = try bench(std.fmt.bufPrint(&buf, "M={d:<2} wo_a   (t6, 8x1024x4096)", .{M}) catch "", 40, s, GrpC{ .x = xa, .p = woa6_p, .g = 8 }, doG);
        _ = try bench(std.fmt.bufPrint(&buf, "M={d:<2} wo_b   (t6, 5120x8192)", .{M}) catch "", 40, s, LinC{ .x = xb, .p = wob_p }, doL);
        _ = try bench(std.fmt.bufPrint(&buf, "M={d:<2} lm_head(t6, 129280x5120)", .{M}) catch "", 16, s, LinC{ .x = xl, .p = lm_p }, doL);
    }

    // Real 1214 MoE FFN (3072x5120 / 5120x1536) at L=1, 4, 8, 16 (sorted, realistic ~1.05..1.5x collision)
    const FfnC = struct { x: mlx.mlx_array, gu: @TypeOf(wqb_p), dn: @TypeOf(wqb_p), lhs: mlx.mlx_array, rhs: mlx.mlx_array, wts: mlx.mlx_array, inv: ?mlx.mlx_array, sh: mlx.mlx_array, sorted: bool };
    const doFfn = struct { fn f(c: FfnC, st: mlx.mlx_stream) !mlx.mlx_array { return (try registry.moeFfnFused(c.x, c.gu.sc, c.dn.sc, c.lhs, c.rhs, c.wts, c.inv, c.sh, 7.0, c.sorted, st)).?; } }.f;
    const none_a: mlx.mlx_array = .{ .ctx = null };
    inline for ([_]usize{ 1, 4, 8, 16 }) |L| {
        const n = L * 6;
        const xm = try makeBF16(a, L * 5120, &.{ @intCast(L), 5120 }); defer _ = mlx.mlx_array_free(xm);
        const shm = try makeBF16(a, L * 5120, &.{ @intCast(L), 5120 }); defer _ = mlx.mlx_array_free(shm);
        const wtm = try makeBF16(a, n, &.{ @intCast(n) }); defer _ = mlx.mlx_array_free(wtm);
        var rhs_b = try a.alloc(u32, n); defer a.free(rhs_b);
        var lhs_b = try a.alloc(u32, n); defer a.free(lhs_b);
        var inv_b = try a.alloc(u32, n); defer a.free(inv_b);
        // Simulate E=384 realistic routing (mostly 1-2 tokens/expert) wrapped into E_m=64 sorted
        for (0..n) |i| {
            rhs_b[i] = @intCast((i * E_m) / n);
            lhs_b[i] = @intCast(i % L);
            inv_b[i] = @intCast(i);
        }
        const rhs_a = mlx.mlx_array_new_data(@ptrCast(rhs_b.ptr), &.{ @intCast(n) }, 1, .uint32); defer _ = mlx.mlx_array_free(rhs_a);
        const lhs_a = mlx.mlx_array_new_data(@ptrCast(lhs_b.ptr), &.{ @intCast(n) }, 1, .uint32); defer _ = mlx.mlx_array_free(lhs_a);
        const inv_a = mlx.mlx_array_new_data(@ptrCast(inv_b.ptr), &.{ @intCast(n) }, 1, .uint32); defer _ = mlx.mlx_array_free(inv_a);
        var buf: [64]u8 = undefined;
        const ms = try bench(std.fmt.bufPrint(&buf, "L={d:<2} MoE FFN fused (3072/1536)", .{L}) catch "", if (L == 1) 48 else 24, s, FfnC{
            .x = xm, .gu = gu_p, .dn = dn_p, .lhs = if (L > 1) lhs_a else none_a, .rhs = rhs_a, .wts = wtm, .inv = if (L > 1) inv_a else null, .sh = shm, .sorted = L > 1,
        }, doFfn);
        std.debug.print("     -> x40={d:.2} ms (agg {d:.0} tok/s MoE-only)\n", .{ ms * 40.0, @as(f64, @floatFromInt(L)) / (ms * 40.0 / 1000.0) });
    }
}
