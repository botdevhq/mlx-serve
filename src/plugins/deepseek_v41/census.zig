//! Minimal compile-time stub for opt-in GPU-timeline microbench hooks (always disabled in standard builds).

const mlx = @import("../../mlx/ffi.zig");

pub const enabled: bool = false;

pub const Segment = struct {
    tag: u64 = 0,
    kind: []const u8 = "",
    rows: usize = 0,
    rep: usize = 0,
};

pub fn begin(_: mlx.mlx_stream, _: *Segment) !void {}
pub fn end(_: *Segment) void {}
pub fn gpuSpanUs(_: u64) ?f64 {
    return null;
}
