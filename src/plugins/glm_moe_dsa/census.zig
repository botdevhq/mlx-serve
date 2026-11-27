//! copied_from: plugins/deepseek_v41/census.zig (the decode dispatch census's recorder; that file is the host
//! module's, this plugin is the stream module's: the C hooks under both are the same objects).
//! PROFILE builds only (`zig build -Dplugin-profile=true`; elsewhere `enabled` is false and everything here compiles
//! to nothing). With `MLX_SERVE_DSV41_CENSUS=FILE` (`--census FILE`) the module records plain decode steps of each
//! request (`module.zig` `censusSegment`) and writes `FILE.p<positions>.json`: every command buffer MLX's GPU stream
//! committed in a step (host commit, GPUStartTime / GPUEndTime, completion), every compute dispatch encoded in it (the
//! pipeline's function name, grid, threads a threadgroup), and the weight bytes a plain step reads. Never changes a value.

const std = @import("std");
const mlx = @import("sdk").mlx;
const env = @import("mlx_host").env;
const log = @import("sdk").log;
const bo = @import("rt/streamed/build_flags.zig");

extern "c" fn usleep(usec: c_uint) c_int;

pub const enabled: bool = bo.dsv41_decode_timers;

pub const TlRow = extern struct { host_commit: u64 = 0, gpu_start: u64 = 0, gpu_end: u64 = 0, host_done: u64 = 0, tag: u64 = 0, status: u64 = 0, queue: u64 = 0 };
pub const CsRow = extern struct { host: u64 = 0, name: u32 = 0, kind: u32 = 0, grid: u64 = 0, tpt: u64 = 0 };

const max_buffers = 1 << 16;
const max_dispatches = 1 << 18;

var tl_rows: [if (enabled) max_buffers else 0]TlRow = undefined;
var cs_rows: [if (enabled) max_dispatches else 0]CsRow = undefined;

const c = if (enabled) struct {
    extern fn dsv41tl_mlx_buffer(s: mlx.mlx_stream) ?*anyopaque;
    extern fn dsv41tl_install(cmdbuf: ?*anyopaque, rows: [*]TlRow, cap: u32) c_int;
    extern fn dsv41tl_rehook(cmdbuf: ?*anyopaque) c_int;
    extern fn dsv41tl_tag(tag: u64) void;
    extern fn dsv41tl_counts(out: *[3]u32) void;
    extern fn dsv41tl_now() u64;
    extern fn dsv41cs_install(rows: [*]CsRow, cap: u32) c_int;
    extern fn dsv41cs_record(on: c_int) void;
    extern fn dsv41cs_reset() void;
    extern fn dsv41cs_counts(out: *[4]u64) void;
    extern fn dsv41cs_name(ix: u32, out: [*]u8, cap: usize) usize;
    extern fn dsv41cs_names() u32;
} else struct {};

/// The census file, or null (not asked, or not a profile build).
pub fn wanted() ?[:0]const u8 {
    if (!enabled) return null;
    const p = env.span(.MLX_SERVE_DSV41_CENSUS) orelse return null;
    return if (p.len > 0) p else null;
}

var names_installed = false;

/// `installNames` without the census file (tests).
pub fn installNamesForce() void {
    if (!enabled or names_installed) return;
    names_installed = c.dsv41cs_install(&cs_rows, max_dispatches) == 0;
}

/// The pipeline-name and dispatch hooks, as early as the model's init (pipelines built before it are unnamed).
pub fn installNames() void {
    if (!enabled or names_installed or wanted() == null) return;
    const rc = c.dsv41cs_install(&cs_rows, max_dispatches);
    names_installed = rc == 0;
    if (rc != 0) log.warn("glm_moe_dsa census: dispatch hooks not installed (rc {d})\n", .{rc});
}

pub const Segment = struct { tag: u64, kind: []const u8, rows: usize, rep: usize, begin: u64 = 0, end: u64 = 0 };

var tl_installed = false;

/// Starts recording segment `tag` on stream `s` (the timeline hooks the stream's current buffer's class first time).
pub fn begin(s: mlx.mlx_stream, seg: *Segment) !void {
    if (!enabled) return;
    const cb = c.dsv41tl_mlx_buffer(s);
    if (!tl_installed) {
        const rc = c.dsv41tl_install(cb, &tl_rows, max_buffers);
        if (rc != 0) return error.CensusTimelineInstall;
        tl_installed = true;
    } else _ = c.dsv41tl_rehook(cb);
    seg.begin = c.dsv41tl_now();
    c.dsv41tl_tag(seg.tag);
    c.dsv41cs_record(1);
}

pub fn end(seg: *Segment) void {
    if (!enabled) return;
    c.dsv41cs_record(0);
    c.dsv41tl_tag(0);
    seg.end = c.dsv41tl_now();
}

pub const Bytes = struct { attention: u64 = 0, q_kv: u64 = 0, wq_b: u64 = 0, wo_a: u64 = 0, wo_b: u64 = 0, comp_idx: u64 = 0, shared: u64 = 0, router: u64 = 0, routed_per_pick: u64 = 0, picks: u64 = 0, head: u64 = 0, layers: u64 = 0 };

/// The census file: segments, buffers, dispatches, names, bytes. Waits for the recorded buffers' completion handlers.
pub fn write(gpa: std.mem.Allocator, s: mlx.mlx_stream, path: []const u8, segs: []const Segment, bytes: Bytes) !void {
    if (!enabled) return;
    try mlx.check(mlx.mlx_synchronize(s));
    var counts: [3]u32 = undefined;
    // the completion handlers run on Metal's threads: wait (bounded) until every committed buffer reported
    for (0..200) |_| {
        c.dsv41tl_counts(&counts);
        if (counts[1] + counts[2] >= counts[0]) break;
        _ = usleep(10_000);
    }
    var cs: [4]u64 = undefined;
    c.dsv41cs_counts(&cs);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.print(gpa, "{{\"version\": 1, \"buffers_committed\": {d}, \"buffers_completed\": {d}, \"buffers_dropped\": {d}, \"dispatches\": {d}, \"dispatches_unnamed\": {d}, \"pipelines_named\": {d}, \"encoder_classes\": {d},\n", .{ counts[0], counts[1], counts[2], cs[0], cs[1], cs[2], cs[3] });
    try buf.print(gpa, "\"bytes\": {{\"attention\": {d}, \"q_kv\": {d}, \"wq_b\": {d}, \"wo_a\": {d}, \"wo_b\": {d}, \"comp_idx\": {d}, \"shared\": {d}, \"router\": {d}, \"routed_per_pick\": {d}, \"picks\": {d}, \"head\": {d}, \"layers\": {d}}},\n\"segments\": [", .{ bytes.attention, bytes.q_kv, bytes.wq_b, bytes.wo_a, bytes.wo_b, bytes.comp_idx, bytes.shared, bytes.router, bytes.routed_per_pick, bytes.picks, bytes.head, bytes.layers });
    for (segs, 0..) |sg, i| try buf.print(gpa, "{s}\n {{\"tag\": {d}, \"kind\": \"{s}\", \"rows\": {d}, \"rep\": {d}, \"begin\": {d}, \"end\": {d}}}", .{ if (i == 0) "" else ",", sg.tag, sg.kind, sg.rows, sg.rep, sg.begin, sg.end });
    try buf.appendSlice(gpa, "],\n\"buffers\": [");
    const nb = @min(@as(usize, counts[0]), max_buffers);
    var first = true;
    for (tl_rows[0..nb]) |r| {
        if (r.tag == 0) continue;
        try buf.print(gpa, "{s}\n [{d}, {d}, {d}, {d}, {d}, {d}, {d}]", .{ if (first) "" else ",", r.host_commit, r.gpu_start, r.gpu_end, r.host_done, r.tag, r.status, r.queue });
        first = false;
    }
    try buf.appendSlice(gpa, "],\n\"dispatch_rows\": [");
    const nd = @min(@as(usize, @intCast(cs[0])), max_dispatches);
    for (cs_rows[0..nd], 0..) |r, i| try buf.print(gpa, "{s}\n [{d}, {d}, {d}, {d}, {d}]", .{ if (i == 0) "" else ",", r.host, r.name, r.kind, r.grid, r.tpt });
    try buf.appendSlice(gpa, "],\n\"names\": [");
    var nm: [256]u8 = undefined;
    for (0..c.dsv41cs_names()) |ix| {
        const n = c.dsv41cs_name(@intCast(ix), &nm, nm.len);
        try buf.print(gpa, "{s}\"", .{if (ix == 0) "" else ", "});
        for (nm[0..n]) |ch| if (ch == '"' or ch == '\\') try buf.print(gpa, "\\{c}", .{ch}) else if (ch < 0x20) try buf.append(gpa, ' ') else try buf.append(gpa, ch);
        try buf.append(gpa, '"');
    }
    try buf.appendSlice(gpa, "]}\n");
    const io = std.Io.Threaded.global_single_threaded.io();
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
    log.info("glm_moe_dsa census: {d} segments, {d} buffers, {d} dispatches ({d} unnamed) -> {s}\n", .{ segs.len, nb, cs[0], cs[1], path });
    c.dsv41cs_reset();
}
