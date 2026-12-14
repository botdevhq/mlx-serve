//! FITQ 1.0 normative specification constants, trellis code table, and CPU reference decoders.
//! Verified bit-exact against all 19 official FORMAT.md §6.8 vectors.
const std = @import("std");

pub const MAGIC = "FITQ";

pub const SYA_K = [4]u32{ 0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED };
pub const FITQ_K0 = [4]u32{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const FITQ_K1 = [4]u32{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const CodeType = enum(u32) {
    t2 = 0,
    t2p5 = 1,
    t3 = 2,
    t3p5 = 3,
    t4 = 4,
    t5 = 5,
    t6 = 6,

    pub fn fromName(s: []const u8) !CodeType {
        if (std.mem.eql(u8, s, "t2")) return .t2;
        if (std.mem.eql(u8, s, "t2p5")) return .t2p5;
        if (std.mem.eql(u8, s, "t3")) return .t3;
        if (std.mem.eql(u8, s, "t3p5")) return .t3p5;
        if (std.mem.eql(u8, s, "t4")) return .t4;
        if (std.mem.eql(u8, s, "t5")) return .t5;
        if (std.mem.eql(u8, s, "t6")) return .t6;
        return error.UnknownCodeType;
    }

    pub const Spec = struct {
        L: u32,
        kS: u32,
        W: u32,
        c256: u32,
        kS_c: u32 = 0,
        f_bits: u32 = 0,
        is_q2: bool = false,
        sc: u32 = 0,
        delta: u32 = 0,

        pub fn isSplit(self: Spec) bool {
            return self.f_bits > 0;
        }
        pub fn centre(self: Spec) f32 {
            return @as(f32, @floatFromInt(self.c256)) / 256.0;
        }
        pub fn centreF64(self: Spec) f64 {
            return @as(f64, @floatFromInt(self.c256)) / 256.0;
        }
    };

    pub fn spec(self: CodeType) Spec {
        return switch (self) {
            .t2 => .{ .L = 32, .kS = 8, .W = 16, .c256 = 32347 },
            .t2p5 => .{ .L = 32, .kS = 10, .W = 20, .c256 = 32347 },
            .t3 => .{ .L = 32, .kS = 12, .W = 24, .c256 = 32347 },
            .t3p5 => .{ .L = 24, .kS = 14, .W = 28, .c256 = 5376, .kS_c = 6, .f_bits = 2, .is_q2 = true, .sc = 1, .delta = 4 },
            .t4 => .{ .L = 32, .kS = 16, .W = 32, .c256 = 7296, .kS_c = 8, .f_bits = 2, .is_q2 = false, .sc = 1, .delta = 4 },
            .t5 => .{ .L = 32, .kS = 20, .W = 40, .c256 = 29312, .kS_c = 8, .f_bits = 3, .is_q2 = false, .sc = 4, .delta = 7 },
            .t6 => .{ .L = 32, .kS = 24, .W = 48, .c256 = 28800, .kS_c = 8, .f_bits = 4, .is_q2 = false, .sc = 4, .delta = 3 },
        };
    }

    pub fn ringWords(self: CodeType, nvals: usize) usize {
        const sp = self.spec();
        const ns = nvals / 4;
        const bits = ns * sp.kS;
        return (bits + 31) / 32;
    }

    pub fn rowWords(self: CodeType, d: usize) usize {
        const sp = self.spec();
        const nfull = d / 256;
        const r = d % 256;
        const tail_bits = (r / 4) * sp.kS;
        return nfull * sp.W + (tail_bits + 31) / 32;
    }
};

pub fn extractWindow(words: []const u32, B: usize, k_step: usize, L: u32, t: usize) u32 {
    const raw_s0: isize = @as(isize, @intCast((t + 1) * k_step)) - @as(isize, @intCast(L));
    const Bi: isize = @intCast(B);
    const s0: usize = @intCast(@mod(raw_s0, Bi));
    if (B == 32 * words.len) {
        const j = s0 / 32;
        const off: u6 = @intCast(s0 % 32);
        const w0: u64 = words[j];
        const w1: u64 = words[if (j + 1 < words.len) j + 1 else 0];
        const comb: u64 = (w0 << 32) | w1;
        const sh: u6 = @intCast(64 - @as(u32, off) - L);
        const mask: u64 = if (L == 32) 0xFFFFFFFF else (@as(u64, 1) << @intCast(L)) - 1;
        return @truncate((comb >> sh) & mask);
    }
    var acc: u32 = 0;
    for (0..L) |k| {
        var p = s0 + k;
        if (p >= B) p -= B;
        const bit: u32 = (words[p >> 5] >> @intCast(31 - (p & 31))) & 1;
        acc = (acc << 1) | bit;
    }
    return acc;
}

pub fn extractFine(wf: []const u32, f_bits: u32, t: usize) u32 {
    if (f_bits == 2) {
        const sh: u5 = @intCast(2 * (t & 3));
        return (wf[t >> 2] >> sh) & 0x03030303;
    }
    if (f_bits == 4) {
        const sh: u5 = @intCast(4 * (t & 1));
        return (wf[t >> 1] >> sh) & 0x0F0F0F0F;
    }
    const g = t >> 3;
    return switch (t & 7) {
        0 => wf[3 * g] & 0x07070707,
        1 => (wf[3 * g] >> 3) & 0x07070707,
        2 => wf[3 * g + 1] & 0x07070707,
        3 => (wf[3 * g + 1] >> 3) & 0x07070707,
        4 => wf[3 * g + 2] & 0x07070707,
        5 => (wf[3 * g + 2] >> 3) & 0x07070707,
        6 => ((wf[3 * g] >> 6) & 0x03030303) | ((wf[3 * g + 1] >> 4) & 0x04040404),
        else => ((wf[3 * g + 1] >> 7) & 0x01010101) | ((wf[3 * g + 2] >> 5) & 0x06060606),
    };
}

/// CPU reference decoder for one ring of `nvals` u8 values (nvals positive multiple of 32).
pub fn decodeRingCpu(words: []const u32, nvals: usize, ct: CodeType, out_q: []u8) !void {
    if (nvals == 0 or (nvals & 31) != 0 or out_q.len < nvals) return error.InvalidRingSize;
    const sp = ct.spec();
    const ns = nvals / 4;
    const nw_exp = ct.ringWords(nvals);
    if (words.len != nw_exp) return error.InvalidWordCount;

    if (sp.isSplit()) {
        const B_c = ns * sp.kS_c;
        const W_c = (B_c + 31) / 32;
        const wc = words[0..W_c];
        const wf = words[W_c..];
        for (0..ns) |t| {
            const state = extractWindow(wc, B_c, sp.kS_c, sp.L, t);
            const f = extractFine(wf, sp.f_bits, t);
            const A = state *% FITQ_K0[t & 3];
            var c = (A & 0x0F0F0F0F) +% ((A >> 4) & 0x0F0F0F0F);
            if (!sp.is_q2) {
                const B_ = state *% FITQ_K1[t & 3];
                c = c +% (B_ & 0x0F0F0F0F);
            }
            const r = sp.sc *% c +% sp.delta *% f;
            out_q[4 * t + 0] = @truncate(r);
            out_q[4 * t + 1] = @truncate(r >> 8);
            out_q[4 * t + 2] = @truncate(r >> 16);
            out_q[4 * t + 3] = @truncate(r >> 24);
        }
    } else {
        const B = ns * sp.kS;
        for (0..ns) |t| {
            const state = extractWindow(words, B, sp.kS, sp.L, t);
            const r1 = state *% SYA_K[t & 3];
            const r = (r1 & 0x87878787) *% 0x11 +% r1;
            out_q[4 * t + 0] = @truncate(r);
            out_q[4 * t + 1] = @truncate(r >> 8);
            out_q[4 * t + 2] = @truncate(r >> 16);
            out_q[4 * t + 3] = @truncate(r >> 24);
        }
    }
}

pub fn checkRingPadBits(words: []const u32, nvals: usize, ct: CodeType) bool {
    if (nvals == 0 or (nvals & 31) != 0) return false;
    const sp = ct.spec();
    const ns = nvals / 4;
    if (sp.isSplit()) {
        const B_c = ns * sp.kS_c;
        const W_c = (B_c + 31) / 32;
        const cpad: u5 = @intCast(32 * W_c - B_c);
        if (cpad > 0 and (words[W_c - 1] & ((@as(u32, 1) << cpad) - 1)) != 0) return false;
        return true;
    }
    const B = ns * sp.kS;
    const nw = (B + 31) / 32;
    const pad: u5 = @intCast(32 * nw - B);
    if (pad > 0 and (words[nw - 1] & ((@as(u32, 1) << pad) - 1)) != 0) return false;
    return true;
}

pub fn f16ToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn qToWeightF32(q: u8, ct: CodeType, unit: f32, srow: f32) f32 {
    const v = (@as(f32, @floatFromInt(q)) - ct.spec().centre()) * unit;
    return v * srow;
}

/// Sylvester FWHT in-place along contiguous blocks of length `block` (fp64), scaled by 1/sqrt(block).
pub fn fwhtInplaceF64(data: []f64, block: usize) void {
    if (block <= 1) return;
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(block)));
    var off: usize = 0;
    while (off < data.len) : (off += block) {
        const seg = data[off .. off + block];
        var h: usize = 1;
        while (h < block) : (h *= 2) {
            var i: usize = 0;
            while (i < block) : (i += 2 * h) {
                for (0..h) |j| {
                    const a = seg[i + j];
                    const b = seg[i + j + h];
                    seg[i + j] = a + b;
                    seg[i + j + h] = a - b;
                }
            }
        }
        for (seg) |*v| v.* *= inv_sqrt;
    }
}

/// FORMAT.md §7.2: W = diag(s_out) had_out W~ had_in diag(s_in) in fp64 -> fp32.
pub fn unrotateCpu(
    a: std.mem.Allocator,
    wt_f32: []const f32,
    N: usize,
    K: usize,
    sig_in: ?[]const u8,
    b_in: usize,
    sig_out: ?[]const u8,
    b_out: usize,
) ![]f32 {
    var x = try a.alloc(f64, N * K);
    defer a.free(x);
    for (wt_f32, 0..) |v, i| x[i] = @floatCast(v);

    if (b_in > 1) {
        const si = sig_in orelse return error.MissingSignIn;
        for (0..N) |r| {
            const row = x[r * K .. (r + 1) * K];
            fwhtInplaceF64(row, b_in);
            for (0..K) |c| {
                if (si[c] != 0) row[c] = -row[c];
            }
        }
    }
    if (b_out > 1) {
        const so = sig_out orelse return error.MissingSignOut;
        var col_buf = try a.alloc(f64, N);
        defer a.free(col_buf);
        for (0..K) |c| {
            for (0..N) |r| col_buf[r] = x[r * K + c];
            fwhtInplaceF64(col_buf, b_out);
            for (0..N) |r| {
                x[r * K + c] = if (so[r] != 0) -col_buf[r] else col_buf[r];
            }
        }
    }
    const out = try a.alloc(f32, N * K);
    for (x, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

pub fn decodeSignBitsSlice(raw: []const u8, n: usize, a: std.mem.Allocator) ![]u8 {
    const out = try a.alloc(u8, n);
    for (0..n) |i| {
        const w_off = (i / 32) * 4;
        const w = std.mem.readInt(u32, raw[w_off .. w_off + 4][0..4], .little);
        out[i] = @intCast((w >> @intCast(i & 31)) & 1);
    }
    return out;
}
