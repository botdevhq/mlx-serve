//! The streaming packs' glue as the engine sees it: mlx-stream compiled in (`stream_glue.zig`), in the module archs'
//! compile unit under `-Dunits` (`stream_table.zig`), or absent (`stream_stub.zig`, Linux and iOS).

const build_options = @import("build_options");
const impl = if (!build_options.mlx_stream)
    @import("stream_stub.zig")
else if (@import("split.zig").active)
    @import("stream_table.zig")
else
    @import("stream_glue.zig");

pub const built = impl.built;
pub const Model = impl.Model;
pub const SamplingParams = impl.SamplingParams;
pub const ConstrainedDecision = impl.ConstrainedDecision;
pub const ConstrainedPrepared = impl.ConstrainedPrepared;
pub const ConstrainedHooks = impl.ConstrainedHooks;
pub const setForeignBytes = impl.setForeignBytes;
pub const loadBytes = impl.loadBytes;
pub const contextLength = impl.contextLength;
pub const noteMaxOutput = impl.noteMaxOutput;
pub const open = impl.open;
pub const close = impl.close;
pub const maxSlots = impl.maxSlots;
pub const batchesDecode = impl.batchesDecode;
pub const batchesSpec = impl.batchesSpec;
pub const canAdmit = impl.canAdmit;
pub const begin = impl.begin;
pub const end = impl.end;
pub const forward = impl.forward;
pub const stepBatch = impl.stepBatch;
pub const position = impl.position;
pub const blockSize = impl.blockSize;
pub const laneName = impl.laneName;
pub const arm = impl.arm;
pub const round = impl.round;
pub const roundConstrained = impl.roundConstrained;
pub const roundBatch = impl.roundBatch;
pub const laneReceipt = impl.laneReceipt;
