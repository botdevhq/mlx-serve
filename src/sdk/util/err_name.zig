//! Errors that cross a compile-unit boundary travel by name: every unit numbers its own error set, so a returned
//! `anyerror` value means something else on the other side.

const std = @import("std");

/// Every error the host tells apart from an engine call. Anything else arrives as `error.EngineFailed`, its name in
/// `last` for the message.
pub const Known = error{
    EmptyPrompt,
    EngineBusy,
    EngineUnsupported,
    GenerationFailed,
    GenerationOutOfMemory,
    GpuContextLost,
    GpuTimeout,
    InsufficientMemory,
    DistWorkerNotJoined,
    LoadFailed,
    NoDefaultModel,
    NotEnoughMemory,
    NotLoaded,
    OutOfMemory,
    PrefillDoesNotFit,
    PromptLogprobsUnavailable,
    Shutdown,
    UnknownModelId,
    WriteFailed,
    QueueFull,
    ModelBusy,
    NotEmbeddingModel,
    NoVisionEncoder,
    MissingVisionWeights,
    Timeout,
    EmbedFailed,
    VisionEncodeFailed,
    CacheExportFailed,
    CacheImportFailed,
    ModelNotReady,
    SlotFailed,
    Open,
    MediaUnsupported,
    VideoUnsupported,
    EngineFailed,
};

/// The name of the last unknown error this thread received, one per thread across every compile unit.
pub const last_tls = @import("shared.zig").SharedThreadLocal([]const u8, "err_name_last", "", @This());
pub inline fn last() []const u8 {
    return last_tls.get().*;
}

/// Look up a `Known` error by name without mutating `last_tls` (safe for non-static/heap slices).
pub fn knownError(name: []const u8) ?Known {
    inline for (@typeInfo(Known).error_set.error_names.?) |e| {
        if (std.mem.eql(u8, name, e)) return @field(Known, e);
    }
    return null;
}

/// The error `name` stands for on this side.
pub fn toError(name: []const u8) Known {
    if (knownError(name)) |k| return k;
    last_tls.get().* = name;
    return error.EngineFailed;
}

/// Turns a call's result name (null = success) into this side's error.
pub fn check(name: ?[]const u8) Known!void {
    if (name) |n| return toError(n);
}

test "err_name: a known name comes back as the same error; an unknown one keeps its name" {
    try std.testing.expectEqual(error.PrefillDoesNotFit, toError("PrefillDoesNotFit"));
    // A load the GPU timed out on answers its own 503, not a generic 500.
    try std.testing.expectEqual(error.GpuTimeout, toError("GpuTimeout"));
    try std.testing.expectEqual(error.EngineFailed, toError("InvalidQwen4Indexer"));
    // The engine's load tells a missing tower (vision off) from a failed load, across the module unit too.
    try std.testing.expectEqual(error.MissingVisionWeights, toError("MissingVisionWeights"));
    try std.testing.expectEqualStrings("InvalidQwen4Indexer", last());
    try check(null);

    // knownError maps known names and returns null for unknown heap slices without touching `last`.
    try std.testing.expectEqual(@as(?Known, error.InsufficientMemory), knownError("InsufficientMemory"));
    try std.testing.expectEqual(@as(?Known, error.MediaUnsupported), knownError("MediaUnsupported"));
    try std.testing.expectEqual(@as(?Known, error.EngineBusy), knownError("EngineBusy"));
    const heap_name = try std.testing.allocator.dupe(u8, "TransientHeapError");
    try std.testing.expectEqual(@as(?Known, null), knownError(heap_name));
    std.testing.allocator.free(heap_name);
    // `last()` must still point to the earlier static slice, never the freed heap buffer.
    try std.testing.expectEqualStrings("InvalidQwen4Indexer", last());
}
