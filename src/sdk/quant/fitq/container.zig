//! Zero-copy FITQ 1.0 container reader (mmap + optional F_NOCACHE pread + SHA-256 verification).
const std = @import("std");
const builtin = @import("builtin");
const spec = @import("spec.zig");
const CodeType = spec.CodeType;

pub const TensorKind = enum {
    packed_mat,
    plain8,
    int8row,
    packedrow,
    exact,
    signs,
};

pub const PartSpan = struct {
    offset: usize,
    nbytes: usize,
};

pub const TensorRecord = struct {
    name: []const u8,
    kind: TensorKind,
    layer: i64,
    role: []const u8,
    shape: []usize,
    code: ?CodeType = null,
    unit: f32 = 0,
    rot_in: usize = 1,
    rot_out: usize = 1,
    sign_in: ?[]const u8 = null,
    dtype: ?[]const u8 = null,
    n_signs: usize = 0,
    block_signs: usize = 0,
    parts: std.StringHashMap(PartSpan),

    pub fn deinit(self: *TensorRecord, a: std.mem.Allocator) void {
        a.free(self.shape);
        self.parts.deinit();
    }
};

fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn align64(x: usize) usize {
    return (x + 63) & ~@as(usize, 63);
}

fn mapFile(path: []const u8) ![]align(std.heap.page_size_min) const u8 {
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
    if (len == 0) return error.FileTooShort;
    const ptr = std.c.mmap(null, len, .{ .READ = true }, .{ .TYPE = .PRIVATE }, fd, 0);
    if (ptr == std.c.MAP_FAILED) return error.MmapFailed;
    const aligned: [*]align(std.heap.page_size_min) const u8 = @ptrCast(@alignCast(ptr));
    return aligned[0..len];
}

pub const UncachedRead = struct {
    buf: []align(std.heap.page_size_max) u8,
    data: []const u8,
};

pub const FitqFile = struct {
    allocator: std.mem.Allocator,
    path: []u8,
    mapped: []align(std.heap.page_size_min) const u8,
    payload_file_offset: usize,
    header_text: []const u8,
    payload: []const u8,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: std.StringHashMap(TensorRecord),

    pub fn open(a: std.mem.Allocator, path: []const u8, verify_hashes: bool) !FitqFile {
        if (comptime builtin.os.tag == .windows) return error.Unsupported;
        const path_dup = try a.dupe(u8, path);
        errdefer a.free(path_dup);
        const mapped = try mapFile(path);
        errdefer _ = std.c.munmap(@constCast(@ptrCast(mapped.ptr)), mapped.len);

        const fsize = mapped.len;
        if (fsize < 16) return error.FileTooShort;
        if (!std.mem.eql(u8, mapped[0..4], spec.MAGIC)) return error.BadMagic;
        const cver = std.mem.readInt(u32, mapped[4..8], .little);
        if (cver != 1) return error.UnsupportedContainerVersion;
        const H_u64 = std.mem.readInt(u64, mapped[8..16], .little);
        const H: usize = @intCast(H_u64);
        if ((16 + H) % 64 != 0 or 16 + H > fsize) return error.BadHeaderLength;

        const raw_hdr = mapped[16 .. 16 + H];
        var trimmed_len = raw_hdr.len;
        while (trimmed_len > 0 and raw_hdr[trimmed_len - 1] == ' ') trimmed_len -= 1;
        if (align64(16 + trimmed_len) - 16 != H) return error.BadHeaderPadding;
        const header_text = raw_hdr[0..trimmed_len];
        const payload = mapped[16 + H ..];

        var parsed = try std.json.parseFromSlice(std.json.Value, a, header_text, .{});
        errdefer parsed.deinit();

        if (parsed.value != .object) return error.HeaderNotObject;
        const root = parsed.value.object;
        const fmt_v = root.get("format") orelse return error.MissingFormat;
        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, spec.MAGIC)) return error.BadFormatField;
        const ver_v = root.get("version") orelse return error.MissingVersion;
        if (ver_v != .integer or ver_v.integer != 1) return error.BadVersionField;
        const meta_v = root.get("meta") orelse return error.MissingMeta;
        if (meta_v != .object) return error.BadMeta;
        const tensors_v = root.get("tensors") orelse return error.MissingTensors;
        if (tensors_v != .object) return error.BadTensors;

        if (verify_hashes) {
            const sig_v = meta_v.object.get("signature") orelse return error.MissingSignature;
            if (sig_v != .string or sig_v.string.len != 64) return error.BadSignature;
            const needle = try std.fmt.allocPrint(a, "\"signature\":\"{s}\"", .{sig_v.string});
            defer a.free(needle);
            const pos = std.mem.indexOf(u8, header_text, needle) orelse return error.SignatureSpanNotFound;
            const hex_start = pos + "\"signature\":\"".len;
            const hcopy = try a.dupe(u8, header_text);
            defer a.free(hcopy);
            @memset(hcopy[hex_start .. hex_start + 64], '0');
            const got_sig = sha256Hex(hcopy);
            if (!std.mem.eql(u8, &got_sig, sig_v.string)) return error.SignatureMismatch;
        }

        var tensors = std.StringHashMap(TensorRecord).init(a);
        errdefer {
            var it = tensors.valueIterator();
            while (it.next()) |rec| rec.deinit(a);
            tensors.deinit();
        }

        const tsha_obj = if (meta_v.object.get("tensor_sha256")) |v| (if (v == .object) v.object else null) else null;

        var tit = tensors_v.object.iterator();
        while (tit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (entry.value_ptr.* != .object) return error.BadTensorRecord;
            const robj = entry.value_ptr.*.object;

            const kind_s = (robj.get("kind") orelse return error.MissingKind).string;
            const kind: TensorKind = if (std.mem.eql(u8, kind_s, "packed"))
                .packed_mat
            else if (std.mem.eql(u8, kind_s, "plain8"))
                .plain8
            else if (std.mem.eql(u8, kind_s, "int8row"))
                .int8row
            else if (std.mem.eql(u8, kind_s, "packedrow"))
                .packedrow
            else if (std.mem.eql(u8, kind_s, "exact"))
                .exact
            else if (std.mem.eql(u8, kind_s, "signs"))
                .signs
            else
                return error.UnknownTensorKind;

            const shape_arr = (robj.get("shape") orelse return error.MissingShape).array;
            const shape = try a.alloc(usize, shape_arr.items.len);
            errdefer a.free(shape);
            for (shape_arr.items, 0..) |sv, i| shape[i] = @intCast(sv.integer);

            var parts = std.StringHashMap(PartSpan).init(a);
            errdefer parts.deinit();
            const parts_obj = (robj.get("parts") orelse return error.MissingParts).object;
            var pit = parts_obj.iterator();
            while (pit.next()) |pe| {
                const pa = pe.value_ptr.*.array;
                const off: usize = @intCast(pa.items[0].integer);
                const nb: usize = @intCast(pa.items[1].integer);
                if (off + nb > payload.len) return error.PartOutOfBounds;
                try parts.put(pe.key_ptr.*, .{ .offset = off, .nbytes = nb });
            }

            if (verify_hashes) {
                const want_hex = (tsha_obj orelse return error.MissingTensorSha256).get(name) orelse return error.MissingTensorSha256;
                var pnames: std.ArrayList([]const u8) = .empty;
                defer pnames.deinit(a);
                var pkit = parts.keyIterator();
                while (pkit.next()) |pk| try pnames.append(a, pk.*);
                std.mem.sort([]const u8, pnames.items, {}, struct {
                    fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.lt);
                var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                for (pnames.items) |pn| {
                    const sp = parts.get(pn).?;
                    hasher.update(payload[sp.offset .. sp.offset + sp.nbytes]);
                }
                var dig: [32]u8 = undefined;
                hasher.final(&dig);
                const got_hex = std.fmt.bytesToHex(dig, .lower);
                if (!std.mem.eql(u8, &got_hex, want_hex.string)) return error.TensorSha256Mismatch;
            }

            var rec = TensorRecord{
                .name = name,
                .kind = kind,
                .layer = (robj.get("layer") orelse return error.MissingLayer).integer,
                .role = (robj.get("role") orelse return error.MissingRole).string,
                .shape = shape,
                .parts = parts,
            };
            if (robj.get("code")) |cv| rec.code = try CodeType.fromName(cv.string);
            if (robj.get("unit")) |uv| rec.unit = switch (uv) {
                .float => @floatCast(uv.float),
                .integer => @floatFromInt(uv.integer),
                else => return error.BadUnit,
            };
            if (robj.get("rot_in")) |v| rec.rot_in = @intCast(v.integer);
            if (robj.get("rot_out")) |v| rec.rot_out = @intCast(v.integer);
            if (robj.get("sign_in")) |v| {
                if (v == .string) rec.sign_in = v.string;
            }
            if (robj.get("dtype")) |v| rec.dtype = v.string;
            if (robj.get("n")) |v| rec.n_signs = @intCast(v.integer);
            if (robj.get("block")) |v| rec.block_signs = @intCast(v.integer);

            try tensors.put(name, rec);
        }

        return .{
            .allocator = a,
            .path = path_dup,
            .mapped = mapped,
            .payload_file_offset = 16 + H,
            .header_text = header_text,
            .payload = payload,
            .parsed_json = parsed,
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *FitqFile) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |rec| rec.deinit(self.allocator);
        self.tensors.deinit();
        self.parsed_json.deinit();
        _ = std.c.munmap(@constCast(@ptrCast(self.mapped.ptr)), self.mapped.len);
        self.allocator.free(self.path);
    }

    pub fn partBytes(self: *const FitqFile, rec: *const TensorRecord, part_name: []const u8) ![]const u8 {
        const sp = rec.parts.get(part_name) orelse return error.MissingPart;
        return self.payload[sp.offset .. sp.offset + sp.nbytes];
    }

    /// Read a part bypassing the macOS page cache (F_NOCACHE) so 200+ GB models never trigger swap/compressor pressure.
    pub fn readPartUncached(self: *const FitqFile, a: std.mem.Allocator, rec: *const TensorRecord, part_name: []const u8) !UncachedRead {
        const sp = rec.parts.get(part_name) orelse return error.MissingPart;
        const abs_off = self.payload_file_offset + sp.offset;
        var pbuf: [std.fs.max_path_bytes]u8 = undefined;
        if (self.path.len >= pbuf.len) return error.NameTooLong;
        @memcpy(pbuf[0..self.path.len], self.path);
        pbuf[self.path.len] = 0;
        const fd = std.c.open(pbuf[0..self.path.len :0], .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileNotFound;
        defer _ = std.c.close(fd);
        if (comptime builtin.os.tag.isDarwin()) {
            _ = std.c.fcntl(fd, std.c.F.NOCACHE, @as(c_int, 1));
        }
        const page = std.heap.page_size_max;
        const lo = std.mem.alignBackward(usize, abs_off, page);
        const hi = std.mem.alignForward(usize, abs_off + sp.nbytes, page);
        const buf = try a.alignedAlloc(u8, .fromByteUnits(page), hi - lo);
        errdefer a.free(buf);
        var done: usize = 0;
        while (done < buf.len) {
            const n = std.c.pread(fd, buf.ptr + done, @min(buf.len - done, 64 << 20), @intCast(lo + done));
            if (n < 0) return error.ReadFailed;
            if (n == 0) break;
            done += @intCast(n);
        }
        if (done < (abs_off - lo) + sp.nbytes) return error.ReadFailed;
        return .{ .buf = buf, .data = buf[abs_off - lo ..][0..sp.nbytes] };
    }

    pub fn decodeSignBits(self: *const FitqFile, rec: *const TensorRecord, part_name: []const u8, n: usize, a: std.mem.Allocator) ![]u8 {
        const raw = try self.partBytes(rec, part_name);
        return spec.decodeSignBitsSlice(raw, n, a);
    }

    pub fn decodeMatrixRotatedCpu(self: *const FitqFile, rec: *const TensorRecord, a: std.mem.Allocator) ![]f32 {
        const N = rec.shape[0];
        const K = rec.shape[1];
        const srow_bytes = try self.partBytes(rec, "s_row");
        const srow = try a.alloc(f32, N);
        defer a.free(srow);
        for (0..N) |r| {
            const bits = std.mem.readInt(u16, srow_bytes[2 * r .. 2 * r + 2][0..2], .little);
            srow[r] = spec.f16ToF32(bits);
        }

        const out = try a.alloc(f32, N * K);
        errdefer a.free(out);
        if (rec.kind == .plain8) {
            const u8_bytes = try self.partBytes(rec, "u8");
            for (0..N) |r| {
                const sr = srow[r];
                for (0..K) |c| {
                    const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * K + c]) - 128);
                    out[r * K + c] = q * sr;
                }
            }
            return out;
        }
        const ct = rec.code orelse return error.MissingCode;
        const W = ct.spec().W;
        const streams = try self.partBytes(rec, "streams");
        const kt = K / 16;
        const nt = N / 16;
        const tile_words = try a.alloc(u32, W);
        defer a.free(tile_words);
        var tile_q: [256]u8 = undefined;

        for (0..nt) |tr| {
            for (0..kt) |tc| {
                const tidx = tr * kt + tc;
                const boff = tidx * W * 4;
                for (0..W) |wi| {
                    tile_words[wi] = std.mem.readInt(u32, streams[boff + 4 * wi .. boff + 4 * wi + 4][0..4], .little);
                }
                try spec.decodeRingCpu(tile_words, 256, ct, &tile_q);
                for (0..16) |lr| {
                    const row = tr * 16 + lr;
                    const sr = srow[row];
                    for (0..16) |lc| {
                        const col = tc * 16 + lc;
                        out[row * K + col] = spec.qToWeightF32(tile_q[lr * 16 + lc], ct, rec.unit, sr);
                    }
                }
            }
        }
        return out;
    }

    pub fn decodeMatrixOrigCpu(self: *const FitqFile, rec: *const TensorRecord, a: std.mem.Allocator) ![]f32 {
        const wt = try self.decodeMatrixRotatedCpu(rec, a);
        defer a.free(wt);
        const N = rec.shape[0];
        const K = rec.shape[1];
        var sig_in: ?[]u8 = null;
        defer if (sig_in) |s| a.free(s);
        if (rec.rot_in > 1) {
            const sname = rec.sign_in orelse return error.MissingSignIn;
            const srec = self.tensors.getPtr(sname) orelse return error.MissingSignRecord;
            sig_in = try self.decodeSignBits(srec, "bits", K, a);
        }
        var sig_out: ?[]u8 = null;
        defer if (sig_out) |s| a.free(s);
        if (rec.rot_out > 1) {
            sig_out = try self.decodeSignBits(rec, "out_signs", N, a);
        }
        return spec.unrotateCpu(a, wt, N, K, sig_in, rec.rot_in, sig_out, rec.rot_out);
    }

    pub fn decodeTableCpu(self: *const FitqFile, rec: *const TensorRecord, a: std.mem.Allocator) ![]f32 {
        const R = rec.shape[0];
        const d = rec.shape[1];
        const scale_bytes = try self.partBytes(rec, "scale");
        const out = try a.alloc(f32, R * d);
        errdefer a.free(out);

        if (rec.kind == .int8row) {
            const u8_bytes = try self.partBytes(rec, "u8");
            for (0..R) |r| {
                const sr = spec.f16ToF32(std.mem.readInt(u16, scale_bytes[2 * r .. 2 * r + 2][0..2], .little));
                for (0..d) |c| {
                    const q: f32 = @floatFromInt(@as(i32, u8_bytes[r * d + c]) - 128);
                    out[r * d + c] = q * sr;
                }
            }
            return out;
        }
        const ct = rec.code orelse return error.MissingCode;
        const W = ct.spec().W;
        const rw = ct.rowWords(d);
        const nfull = d / 256;
        const rem = d % 256;
        const rem_w = if (rem > 0) ct.ringWords(rem) else 0;
        const streams = try self.partBytes(rec, "streams");
        const words = try a.alloc(u32, @max(W, rem_w));
        defer a.free(words);
        var qbuf: [256]u8 = undefined;

        for (0..R) |r| {
            const sr = spec.f16ToF32(std.mem.readInt(u16, scale_bytes[2 * r .. 2 * r + 2][0..2], .little));
            var woff = r * rw;
            var col: usize = 0;
            for (0..nfull) |_| {
                for (0..W) |wi| {
                    const bo = (woff + wi) * 4;
                    words[wi] = std.mem.readInt(u32, streams[bo .. bo + 4][0..4], .little);
                }
                try spec.decodeRingCpu(words[0..W], 256, ct, &qbuf);
                for (0..256) |i| out[r * d + col + i] = spec.qToWeightF32(qbuf[i], ct, rec.unit, sr);
                woff += W;
                col += 256;
            }
            if (rem > 0) {
                for (0..rem_w) |wi| {
                    const bo = (woff + wi) * 4;
                    words[wi] = std.mem.readInt(u32, streams[bo .. bo + 4][0..4], .little);
                }
                try spec.decodeRingCpu(words[0..rem_w], rem, ct, qbuf[0..rem]);
                for (0..rem) |i| out[r * d + col + i] = spec.qToWeightF32(qbuf[i], ct, rec.unit, sr);
            }
        }
        return out;
    }
};

/// Lightweight header-only FITQ reader backed by a single F_NOCACHE file descriptor (zero mmap!).
/// Designed for streaming 200-500 GB containers (DeepSeek-V4.1, GLM-5.3) without polluting macOS page cache.
pub const FitqStream = struct {
    allocator: std.mem.Allocator,
    path: []u8,
    fd: c_int,
    file_size: u64,
    payload_file_offset: u64,
    header_buf: []u8,
    parsed_json: std.json.Parsed(std.json.Value),
    tensors: std.StringHashMap(TensorRecord),

    pub fn open(a: std.mem.Allocator, path: []const u8) !FitqStream {
        if (comptime builtin.os.tag == .windows) return error.Unsupported;
        const path_z = try std.fmt.allocPrintSentinel(a, "{s}", .{path}, 0);
        defer a.free(path_z);
        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenFailed;
        errdefer _ = std.c.close(fd);
        if (comptime builtin.os.tag == .macos) {
            const F_NOCACHE: c_int = 48;
            const F_RDAHEAD: c_int = 45;
            _ = std.c.fcntl(fd, F_NOCACHE, @as(c_int, 1));
            _ = std.c.fcntl(fd, F_RDAHEAD, @as(c_int, 0));
        }

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.StatFailed;
        const fsize: u64 = @intCast(st.size);
        if (fsize < 16) return error.FileTooShort;

        var lead: [16]u8 = undefined;
        try preadExact(fd, &lead, 0);
        if (!std.mem.eql(u8, lead[0..4], spec.MAGIC)) return error.BadMagic;
        const cver = std.mem.readInt(u32, lead[4..8], .little);
        if (cver != 1) return error.UnsupportedContainerVersion;
        const H_u64 = std.mem.readInt(u64, lead[8..16], .little);
        if (H_u64 > 256 * 1024 * 1024) return error.BadHeaderLength;
        const H: usize = @intCast(H_u64);
        if ((16 + H) % 64 != 0 or 16 + H_u64 > fsize) return error.BadHeaderLength;

        const hbuf = try a.alloc(u8, H);
        errdefer a.free(hbuf);
        try preadExact(fd, hbuf, 16);

        var trimmed_len = hbuf.len;
        while (trimmed_len > 0 and hbuf[trimmed_len - 1] == ' ') trimmed_len -= 1;
        if (align64(16 + trimmed_len) - 16 != H) return error.BadHeaderPadding;
        const header_text = hbuf[0..trimmed_len];
        const payload_len: u64 = fsize - (16 + H_u64);

        var parsed = try std.json.parseFromSlice(std.json.Value, a, header_text, .{});
        errdefer parsed.deinit();
        if (parsed.value != .object) return error.HeaderNotObject;
        const root = parsed.value.object;
        const fmt_v = root.get("format") orelse return error.MissingFormat;
        if (fmt_v != .string or !std.mem.eql(u8, fmt_v.string, spec.MAGIC)) return error.BadFormatField;
        const ver_v = root.get("version") orelse return error.MissingVersion;
        if (ver_v != .integer or ver_v.integer != 1) return error.BadVersionField;
        const tensors_v = root.get("tensors") orelse return error.MissingTensors;
        if (tensors_v != .object) return error.BadTensors;

        var tensors = std.StringHashMap(TensorRecord).init(a);
        errdefer {
            var it = tensors.valueIterator();
            while (it.next()) |rec| rec.deinit(a);
            tensors.deinit();
        }

        var tit = tensors_v.object.iterator();
        while (tit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (entry.value_ptr.* != .object) return error.BadTensorRecord;
            const robj = entry.value_ptr.*.object;
            const kind_s = (robj.get("kind") orelse return error.MissingKind).string;
            const kind: TensorKind = if (std.mem.eql(u8, kind_s, "packed"))
                .packed_mat
            else if (std.mem.eql(u8, kind_s, "plain8"))
                .plain8
            else if (std.mem.eql(u8, kind_s, "int8row"))
                .int8row
            else if (std.mem.eql(u8, kind_s, "packedrow"))
                .packedrow
            else if (std.mem.eql(u8, kind_s, "exact"))
                .exact
            else if (std.mem.eql(u8, kind_s, "signs"))
                .signs
            else
                return error.UnknownKind;

            const shape_arr = (robj.get("shape") orelse return error.MissingShape).array;
            const shape = try a.alloc(usize, shape_arr.items.len);
            errdefer a.free(shape);
            for (shape_arr.items, 0..) |sv, i| shape[i] = @intCast(sv.integer);

            var parts = std.StringHashMap(PartSpan).init(a);
            errdefer parts.deinit();
            const parts_obj = (robj.get("parts") orelse return error.MissingParts).object;
            var pit = parts_obj.iterator();
            while (pit.next()) |pe| {
                const pa = pe.value_ptr.*.array;
                const off: usize = @intCast(pa.items[0].integer);
                const nb: usize = @intCast(pa.items[1].integer);
                if (@as(u64, off) + @as(u64, nb) > payload_len) return error.PartOutOfBounds;
                try parts.put(pe.key_ptr.*, .{ .offset = off, .nbytes = nb });
            }

            var rec = TensorRecord{
                .name = name,
                .kind = kind,
                .layer = (robj.get("layer") orelse return error.MissingLayer).integer,
                .role = (robj.get("role") orelse return error.MissingRole).string,
                .shape = shape,
                .parts = parts,
            };
            if (robj.get("code")) |cv| rec.code = try CodeType.fromName(cv.string);
            if (robj.get("unit")) |uv| rec.unit = switch (uv) {
                .float => @floatCast(uv.float),
                .integer => @floatFromInt(uv.integer),
                else => return error.BadUnit,
            };
            if (robj.get("rot_in")) |v| rec.rot_in = @intCast(v.integer);
            if (robj.get("rot_out")) |v| rec.rot_out = @intCast(v.integer);
            if (robj.get("sign_in")) |v| {
                if (v == .string) rec.sign_in = v.string;
            }
            if (robj.get("dtype")) |v| rec.dtype = v.string;
            if (robj.get("n")) |v| rec.n_signs = @intCast(v.integer);
            if (robj.get("block")) |v| rec.block_signs = @intCast(v.integer);

            try tensors.put(name, rec);
        }

        const path_dup = try a.dupe(u8, path);
        errdefer a.free(path_dup);
        return .{
            .allocator = a,
            .path = path_dup,
            .fd = fd,
            .file_size = fsize,
            .payload_file_offset = 16 + H_u64,
            .header_buf = hbuf,
            .parsed_json = parsed,
            .tensors = tensors,
        };
    }

    pub fn deinit(self: *FitqStream) void {
        var it = self.tensors.valueIterator();
        while (it.next()) |rec| rec.deinit(self.allocator);
        self.tensors.deinit();
        self.parsed_json.deinit();
        self.allocator.free(self.header_buf);
        _ = std.c.close(self.fd);
        self.allocator.free(self.path);
    }

    pub fn partFileSpan(self: *const FitqStream, rec: *const TensorRecord, part_name: []const u8) !struct { offset: u64, nbytes: usize } {
        const sp = rec.parts.get(part_name) orelse return error.MissingPart;
        return .{ .offset = self.payload_file_offset + @as(u64, sp.offset), .nbytes = sp.nbytes };
    }

    pub fn preadPartInto(self: *const FitqStream, rec: *const TensorRecord, part_name: []const u8, dst: []u8) !void {
        const sp = try self.partFileSpan(rec, part_name);
        if (dst.len != sp.nbytes) return error.BadPartSize;
        try preadExact(self.fd, dst, sp.offset);
    }

    pub fn preadPartAlloc(self: *const FitqStream, a: std.mem.Allocator, rec: *const TensorRecord, part_name: []const u8) ![]u8 {
        const sp = try self.partFileSpan(rec, part_name);
        const buf = try a.alloc(u8, sp.nbytes);
        errdefer a.free(buf);
        try preadExact(self.fd, buf, sp.offset);
        return buf;
    }

    pub fn preadRange(self: *const FitqStream, file_offset: u64, dst: []u8) !void {
        try preadExact(self.fd, dst, file_offset);
    }
};

fn preadExact(fd: c_int, dst: []u8, file_offset: u64) !void {
    if (dst.len == 0) return;
    if (comptime builtin.os.tag == .macos) {
        // macOS APFS F_NOCACHE silently falls back to populating the unified buffer cache
        // unless file offset, length, and destination pointer are all 16 KiB page-aligned.
        const PAGE: usize = 16384;
        var stack_stage: [64 * 1024]u8 align(PAGE) = undefined;
        var heap_stage: ?[]align(PAGE) u8 = null;
        defer if (heap_stage) |b| std.heap.page_allocator.free(b);
        const stage: []align(PAGE) u8 = if (dst.len <= 32 * 1024)
            &stack_stage
        else blk: {
            const want_cap: usize = @min(@as(usize, 4 * 1024 * 1024), std.mem.alignForward(usize, dst.len + PAGE, PAGE));
            const b = try std.heap.page_allocator.alignedAlloc(u8, .fromByteUnits(PAGE), want_cap);
            heap_stage = b;
            break :blk b;
        };
        var done: usize = 0;
        while (done < dst.len) {
            const cur_off: u64 = file_offset + done;
            const aligned_off: u64 = cur_off & ~@as(u64, PAGE - 1);
            const prefix: usize = @intCast(cur_off - aligned_off);
            const rem: usize = dst.len - done;
            const take: usize = @min(rem, stage.len - prefix);
            const want_end: usize = std.mem.alignForward(usize, prefix + take, PAGE);
            var got: usize = 0;
            while (got < prefix + take) {
                const rc = std.c.pread(fd, stage.ptr + got, want_end - got, @intCast(aligned_off + got));
                if (rc < 0) return error.ReadFailed;
                if (rc == 0) return error.UnexpectedEof;
                got += @intCast(rc);
            }
            @memcpy(dst[done .. done + take], stage[prefix .. prefix + take]);
            done += take;
        }
        return;
    }
    var done: usize = 0;
    while (done < dst.len) {
        const chunk: usize = @min(dst.len - done, 64 * 1024 * 1024);
        const rc = std.c.pread(fd, dst.ptr + done, chunk, @intCast(file_offset + done));
        if (rc < 0) return error.ReadFailed;
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
}
