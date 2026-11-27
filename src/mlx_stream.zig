//! mlx-stream: native streaming stack for Full GLM-5.3 (`glm_moe_dsa`), rooted here and bound by
//! `src/engines/mlx/modules/stream_glue.zig`. Its runtime lives under `src/plugins/glm_moe_dsa/rt/` so it stays
//! isolated from `src/sdk/weights/streamed/`.

pub const plugin = sdk.Plugin{
    .name = "mlx-stream",
    .api = .{ .major = 2, .minor = 1 },
    .mlx = "v0.32.3",
    .macos_only = true,
    .provides = .{ .arch = @import("plugins/glm_moe_dsa/arch.zig") },
};

pub const glm = struct {
    pub const arch = @import("plugins/glm_moe_dsa/arch.zig");
    pub const default_context: u64 = @import("plugins/glm_moe_dsa/rt/streamed/phase_memory.zig").fill_prompt_tokens;
    pub const generation_headroom: u64 = @import("plugins/glm_moe_dsa/settings.zig").Config.default_max_output;
};

pub const archs = .{@import("plugins/glm_moe_dsa/arch.zig")};
pub const sdk = @import("sdk");
pub const shared_state = .{ @import("plugins/glm_moe_dsa/rt/streamed/sdk_ext/expert.zig").expertState_shared, sdk.memory.memoryState_shared };
