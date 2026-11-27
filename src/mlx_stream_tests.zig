//! Test root for the in-tree Full GLM-5.3 (`glm_moe_dsa`) stack.

comptime {
    _ = @import("plugins/glm_moe_dsa/arch.zig");
    _ = @import("plugins/glm_moe_dsa/glm_moe_dsa.zig");
    _ = @import("plugins/glm_moe_dsa/settings.zig");
    _ = @import("plugins/glm_moe_dsa/bank.zig");
    _ = @import("plugins/glm_moe_dsa/bill.zig");
    _ = @import("plugins/glm_moe_dsa/cache.zig");
    _ = @import("plugins/glm_moe_dsa/experts.zig");
    _ = @import("plugins/glm_moe_dsa/graph.zig");
    _ = @import("plugins/glm_moe_dsa/module.zig");
    _ = @import("plugins/glm_moe_dsa/mtp.zig");
    _ = @import("plugins/glm_moe_dsa/dflash2.zig");
    _ = @import("plugins/glm_moe_dsa/hybrid_draft.zig");
    _ = @import("plugins/glm_moe_dsa/router.zig");
    _ = @import("plugins/glm_moe_dsa/rowexact.zig");
    _ = @import("plugins/glm_moe_dsa/topk.zig");
    _ = @import("plugins/glm_moe_dsa/trunk_kernels.zig");
    _ = @import("plugins/glm_moe_dsa/trunk_selfcheck.zig");
    _ = @import("plugins/glm_moe_dsa/real_shapes_test.zig");
}
