//! The pinned Metal kernel registry of GLM-5.3's trunk routes: the indexer's top-k (`topk.zig`: one buffer of rows, or
//! up to eight rows of their own lengths in one launch; one decode row's parallel selection and its head sum) and the
//! decode lane's routed combine (`experts.zig`). The texts
//! under kernels/glm_moe_dsa/ with a manifest of their signatures, template parameters, threadgroups, registered
//! instantiations (GLM-5.3's and the tiny fixture's) and checks, pinned by its sha256. `Registry.init` checks the manifest against `manifest_sha256` and every text against the manifest, once, and
//! refuses by name; `Registry.bind` builds the mlx fast kernels on a GPU stream, once. The set is
//! `sdk_ext.kernels.KernelSet`'s: the module builds it at its construction, where a route takes a kernel, and runs each
//! route's kernels once at the model's instantiation there (`selfcheck`), never inside a request.

const std = @import("std");
const host_caps = @import("rt/streamed/host_caps.zig");
const mlx = @import("sdk").mlx;
const kset = @import("rt/streamed/sdk_ext/kernel_set.zig");
/// The registry's self-check plan (`sdk_ext.kernels.KernelSet(R)` runs it; the module at its construction).
pub const selfcheck = @import("trunk_selfcheck.zig");

const Allocator = std.mem.Allocator;

/// sha256 of kernels/glm_moe_dsa/manifest.json: pins every text.
pub const manifest_sha256 = "07a266dbf57935023e7468e7d0349636703edb99c2d36ab7ee21d61edf0e9647";
pub const format = "mlx-stream-glm-trunk-kernels-v1";
const dir = "kernels/";

/// Every kernel of the registry; the tag is the kernel's MLX name and its file name.
pub const Kernel = enum {
    glm_moe_dsa_topk,
    glm_moe_dsa_topk_rows1,
    glm_moe_dsa_topk_rows2,
    glm_moe_dsa_topk_rows3,
    glm_moe_dsa_topk_rows4,
    glm_moe_dsa_topk_rows5,
    glm_moe_dsa_topk_rows6,
    glm_moe_dsa_topk_rows7,
    glm_moe_dsa_topk_rows8,
    glm_moe_dsa_combine,
    glm_moe_dsa_dec_up,
    glm_moe_dsa_dec_down,
    glm_moe_dsa_dec_up_em,
    glm_moe_dsa_dec_down_em,
    glm_moe_dsa_sel_part,
    glm_moe_dsa_sel_plan,
    glm_moe_dsa_sel_take,
    glm_moe_dsa_sel_rank,
    glm_moe_dsa_idx_sum,
    glm_moe_dsa_rt_gemv,
    glm_moe_dsa_rt_pick,
    glm_moe_dsa_vqmv,
    glm_moe_dsa_dec_up_mr,
    glm_moe_dsa_dec_down_mr,
    glm_moe_dsa_dec_comb,
    glm_moe_dsa_mtp_up,
    glm_moe_dsa_mtp_down,
    glm_moe_dsa_rt_gemv_mr,
    glm_moe_dsa_vqmv3d,
    glm_moe_dsa_sdpa_idx,
    glm_moe_dsa_idx_score,
    glm_moe_dsa_attn_qk_nax,
    glm_moe_dsa_attn_pv_nax,
    glm_moe_dsa_idx_sum_mr,
    glm_moe_dsa_vqmv_in,
    glm_moe_dsa_vqmv_qb,
    glm_moe_dsa_moe_prep,
    glm_moe_dsa_prefill_combine,
};

/// One decode row's router (`router.zig`, the fused router): the logits, then the choice.
pub const router_kernels = [_]Kernel{ .glm_moe_dsa_rt_gemv, .glm_moe_dsa_rt_pick, .glm_moe_dsa_rt_gemv_mr };

/// Zero-sync resident MoE prefill kernels (`experts.zig` `callResidentWideRes`): index prep and fused combine+shared+res.
pub const prefill_moe_kernels = [_]Kernel{ .glm_moe_dsa_moe_prep, .glm_moe_dsa_prefill_combine };

/// One decode row's parallel selection (`topk.zig` `selectRow`), in launch order: the radix levels, the plan, the
/// compaction, the rank.
pub const select_kernels = [_]Kernel{ .glm_moe_dsa_sel_part, .glm_moe_dsa_sel_plan, .glm_moe_dsa_sel_take, .glm_moe_dsa_sel_rank };

/// The resident fused decode route's kernels (`experts.zig` `fused`): gate / up / activation, then down / combine.
pub const fused_kernels = [_]Kernel{ .glm_moe_dsa_dec_up, .glm_moe_dsa_dec_down };

/// The same route in expert-major order (`decode_expert_major`): the up launch's simdgroups of one slot consecutive,
/// paired with expert-major down (`dec_down_mr`) + L2 combine (`dec_comb`).
pub const fused_em_kernels = [_]Kernel{ .glm_moe_dsa_dec_up_em, .glm_moe_dsa_dec_down_em };

/// Multi-row deduplicated resident fused decode kernels (`R = 1..8`, bit-exact to serial `fused_em_kernels`).
pub const fused_mr_kernels = [_]Kernel{ .glm_moe_dsa_dec_up_mr, .glm_moe_dsa_dec_down_mr, .glm_moe_dsa_dec_comb };

/// Routed-only 1-row fused MoE kernels for the MTP affine draft layer.
pub const mtp_fused_kernels = [_]Kernel{ .glm_moe_dsa_mtp_up, .glm_moe_dsa_mtp_down };

/// Zero-copy sparse MLA decode kernels (`R = 1..8`): exact Metal 4 NAX (`attn_qk_nax`, `attn_pv_nax`) + scalar `sdpa_idx`.
pub const attn_kernels = [_]Kernel{.glm_moe_dsa_sdpa_idx};
pub const attn_nax_kernels = [_]Kernel{ .glm_moe_dsa_attn_qk_nax, .glm_moe_dsa_attn_pv_nax };

/// The top-k's kernels: the one-buffer form, then the forms of 1 to `max_topk_rows` rows.
pub const topk_kernels = [_]Kernel{ .glm_moe_dsa_topk, .glm_moe_dsa_topk_rows1, .glm_moe_dsa_topk_rows2, .glm_moe_dsa_topk_rows3, .glm_moe_dsa_topk_rows4, .glm_moe_dsa_topk_rows5, .glm_moe_dsa_topk_rows6, .glm_moe_dsa_topk_rows7, .glm_moe_dsa_topk_rows8 };

/// The most rows of their own lengths one top-k launch takes (its lengths ride in `params`' eight slots).
pub const max_topk_rows = 8;

/// The top-k kernel of `rows` rows of their own lengths (1 to `max_topk_rows`).
pub fn topkRowsKernel(rows: usize) Kernel {
    std.debug.assert(rows >= 1 and rows <= max_topk_rows);
    return topk_kernels[rows];
}

/// The headers a kernel's text follows: `fp_contract_off` keeps the combine's and the head sum's products and sums
/// rounded apart; `dec_qmv4` is MLX's 4-bit affine `qmv_fast` arithmetic for the fused decode route (its combine part
/// rounded apart); `sel` is the parallel selection's order key and its level's digit; `nax` includes Metal 4 tensor ops.
pub const Header = enum { fp_contract_off, dec_qmv4, sel, nax };

pub fn headerFile(h: Header) []const u8 {
    return switch (h) {
        inline else => |t| "header_" ++ @tagName(t) ++ ".metal",
    };
}

/// `compile`: the kernel builds, binds and completes one launch over zeros at an instantiation (the construction's
/// acceptance). Its numerics are the device tests' (topk.zig: argpartition's ids and order; experts.zig: the op
/// chain's bits).
pub const Check = enum { compile };
pub const Family = enum { topk, combine, fused, select, score, router, verify, verify3d, attn, idx_score };

pub const n_kernels = std.meta.fieldNames(Kernel).len;
pub const n_headers = std.meta.fieldNames(Header).len;
/// Metal binds at most 31 buffers to a kernel; the combine's other three are `loc`, `w` and `out`.
pub const max_combine_parts = 31 - 3;
pub const max_inputs = max_combine_parts + 2;
pub const max_outputs = 5;
pub const max_template = 4;
pub const max_headers = 1;

/// One registered instantiation: the template's `K` (the top-k's k; the combine's and the fused route's routed rows
/// per token), the hidden size `H` (0 for the top-k) and the fused route's intermediate size `N` (0 elsewhere).
pub const Instance = struct { k: u32, hidden: u32 = 0, inter: u32 = 0 };

/// The instantiations this build serves, which the manifest must register as they are: the top-k's (GLM-5.3's
/// index_topk 2048, the DSA kernels' fixture's 64, the tiny fixture's 8) and the combine's (GLM-5.3's hidden 6144 at
/// the routed top-8, the tiny fixture's 128). A route at any other is not installed (argpartition, the op chain's
/// combine).
pub const topk_instances = [_]Instance{ .{ .k = 2048 }, .{ .k = 64 }, .{ .k = 8 } };
pub const combine_instances = [_]Instance{ .{ .k = 8, .hidden = 6144 }, .{ .k = 8, .hidden = 128 } };
/// The fused decode route's: GLM-5.3's (top-8 of hidden 6144, intermediate 2048) and a small one for the device test.
/// Both sizes are multiples of 512: below that MLX's own product is another kernel with other sums.
pub const fused_instances = [_]Instance{ .{ .k = 8, .hidden = 6144, .inter = 2048 }, .{ .k = 8, .hidden = 1024, .inter = 512 } };

/// The head sum's: GLM-5.3's 32 index heads, one a lane (`K` its template name). MLX's own column sum is another
/// kernel below 32 rows and takes two rows a lane past 32.
pub const score_instances = [_]Instance{.{ .k = 32 }};

/// The fused router's: GLM-5.3's (hidden 6144, 256 routed experts, top-8) and a small one for the device test. MLX's
/// f32 matmul of one row is the `gemv` the logits launch follows only where H >= 16 N (a multiple of 1024 here); the
/// choice takes one threadgroup of N threads (32 to 1024, a multiple of 32).
pub const router_instances = [_]Instance{ .{ .k = 8, .hidden = 6144, .inter = 256 }, .{ .k = 8, .hidden = 1024, .inter = 64 } };

/// The row-exact verify's projection (`rowexact.zig`, the draft lane's verify): `K` rows of a 4-bit affine weight at
/// group 64 in one launch, each row MLX's one-row `qmv_fast` (H a multiple of 512, N of 8, both runtime): 2 to 16 rows
/// (covers solo MTP/DFlash2 up to 8 and batched multi-slot spec verify up to 16).
pub const verify_instances = [_]Instance{
    .{ .k = 2 },  .{ .k = 3 },  .{ .k = 4 },  .{ .k = 5 },  .{ .k = 6 },
    .{ .k = 7 },  .{ .k = 8 },  .{ .k = 9 },  .{ .k = 10 }, .{ .k = 11 },
    .{ .k = 12 }, .{ .k = 13 }, .{ .k = 14 }, .{ .k = 15 }, .{ .k = 16 },
};
pub const verify3d_instances = [_]Instance{
    .{ .k = 1 },  .{ .k = 2 },  .{ .k = 3 },  .{ .k = 4 },  .{ .k = 5 },  .{ .k = 6 },  .{ .k = 7 },  .{ .k = 8 },
    .{ .k = 9 },  .{ .k = 10 }, .{ .k = 11 }, .{ .k = 12 }, .{ .k = 13 }, .{ .k = 14 }, .{ .k = 15 }, .{ .k = 16 },
};
pub const attn_instances = [_]Instance{.{ .k = 64, .hidden = 512, .inter = 64 }};

/// Whether the verify's projection serves `rows` rows in one launch.
pub fn registersVerify(rows: u32) bool {
    for (verify_instances) |i| if (i.k == rows) return true;
    return false;
}

pub fn registersVerify3d(rows: u32) bool {
    for (verify3d_instances) |i| if (i.k == rows) return true;
    return false;
}

pub fn registersAttn(heads: u32, kv_lora: u32, rope_dim: u32) bool {
    for (attn_instances) |i| if (i.k == heads and i.hidden == kv_lora and i.inter == rope_dim) return true;
    return false;
}

pub fn isNaxKernel(k: Kernel) bool {
    return k == .glm_moe_dsa_idx_score or k == .glm_moe_dsa_attn_qk_nax or k == .glm_moe_dsa_attn_pv_nax;
}

/// Whether the fused router serves `k` of `experts` routed experts at `hidden`.
pub fn registersRouter(k: u32, hidden: u32, experts: u32) bool {
    for (router_instances) |i| if (i.k == k and i.hidden == hidden and i.inter == experts) return true;
    return false;
}

/// Whether the head sum serves `heads` index heads.
pub fn registersScore(heads: u32) bool {
    for (score_instances) |i| if (i.k == heads) return true;
    return false;
}

/// Whether the top-k route serves a top `k`: an instantiation the registry registers.
pub fn registersTopk(k: u32) bool {
    for (topk_instances) |i| if (i.k == k) return true;
    return false;
}

/// Whether the combine route serves `k` routed rows per token at hidden size `hidden`.
pub fn registersCombine(k: u32, hidden: u32) bool {
    for (combine_instances) |i| if (i.k == k and i.hidden == hidden) return true;
    return false;
}

/// Whether the fused decode route serves `k` routed experts at `hidden` / `inter`.
pub fn registersFused(k: u32, hidden: u32, inter: u32) bool {
    for (fused_instances) |i| if (i.k == k and i.hidden == hidden and i.inter == inter) return true;
    return false;
}

pub fn familyOf(k: Kernel) Family {
    return switch (k) {
        .glm_moe_dsa_combine => .combine,
        .glm_moe_dsa_dec_up, .glm_moe_dsa_dec_down, .glm_moe_dsa_dec_up_em, .glm_moe_dsa_dec_down_em, .glm_moe_dsa_dec_up_mr, .glm_moe_dsa_dec_down_mr, .glm_moe_dsa_dec_comb, .glm_moe_dsa_mtp_up, .glm_moe_dsa_mtp_down, .glm_moe_dsa_moe_prep, .glm_moe_dsa_prefill_combine => .fused,
        .glm_moe_dsa_sel_part, .glm_moe_dsa_sel_plan, .glm_moe_dsa_sel_take, .glm_moe_dsa_sel_rank => .select,
        .glm_moe_dsa_idx_sum, .glm_moe_dsa_idx_sum_mr => .score,
        .glm_moe_dsa_rt_gemv, .glm_moe_dsa_rt_pick, .glm_moe_dsa_rt_gemv_mr => .router,
        .glm_moe_dsa_vqmv, .glm_moe_dsa_vqmv_in, .glm_moe_dsa_vqmv_qb => .verify,
        .glm_moe_dsa_vqmv3d => .verify3d,
        .glm_moe_dsa_sdpa_idx, .glm_moe_dsa_attn_qk_nax, .glm_moe_dsa_attn_pv_nax => .attn,
        .glm_moe_dsa_idx_score => .idx_score,
        else => .topk,
    };
}

pub const Texts = struct {
    manifest: []const u8,
    sources: [n_kernels][:0]const u8,
    headers: [n_headers][:0]const u8,
};

pub const embedded: Texts = .{
    .manifest = @embedFile(dir ++ "manifest.json"),
    .sources = embedSources(),
    .headers = embedHeaders(),
};

fn embedSources() [n_kernels][:0]const u8 {
    var out: [n_kernels][:0]const u8 = undefined;
    inline for (std.meta.fieldNames(Kernel), 0..) |name, i| out[i] = @embedFile(dir ++ name ++ ".metal");
    return out;
}

fn embedHeaders() [n_headers][:0]const u8 {
    var out: [n_headers][:0]const u8 = undefined;
    inline for (comptime std.enums.values(Header), 0..) |h, i| out[i] = @embedFile(dir ++ comptime headerFile(h));
    return out;
}

pub const Refusal = error{
    ManifestNotPinned,
    ManifestSyntax,
    ManifestFormat,
    UnknownKernel,
    MissingKernel,
    DuplicateKernel,
    UnknownHeader,
    MissingHeader,
    TextSha256Mismatch,
    SchemaInvalid,
    InstancesNotServed,
    InstanceNotRegistered,
    NotGpuStream,
    KernelCreateFailed,
};

pub const Diag = @import("sdk").Diag;

const refuse = @import("rt/streamed/sdk_ext/expert/bank_file.zig").refuse;

/// An argument's name and dtype; an argument of dtype "T" takes the launch's template dtype T.
pub const Arg = struct { name: [:0]const u8, dtype: ?mlx.mlx_dtype };

pub const Entry = struct {
    kernel: Kernel,
    family: Family,
    source: [:0]const u8,
    headers: []const Header,
    /// the headers' texts in order, concatenated: the one header mlx compiles before `source` ("" without one)
    header_text: [:0]const u8,
    text_sha256: [32]u8,
    inputs: []const Arg,
    outputs: []const Arg,
    template: []const [:0]const u8,
    threadgroup: [3]u32,
    instances: []const Instance,
    checks: std.EnumSet(Check),

    pub fn registered(e: *const Entry, inst: Instance) bool {
        for (e.instances) |i| if (std.meta.eql(i, inst)) return true;
        return false;
    }
};

pub const Registry = struct {
    arena: std.heap.ArenaAllocator,
    entries: [n_kernels]Entry,
    headers: [n_headers][:0]const u8,
    manifest_hex: [64]u8,

    /// Parses the manifest, checks it against `pin` (hex sha256) and every text against it, once.
    pub fn init(gpa: Allocator, texts: *const Texts, pin: []const u8, diag: ?*Diag) (Refusal || Allocator.Error)!Registry {
        const got = try kset.checkPin(texts.manifest, pin, "glm trunk kernels", diag);
        var reg: Registry = .{ .arena = .init(gpa), .entries = undefined, .headers = texts.headers, .manifest_hex = got };
        errdefer reg.arena.deinit();
        const a = reg.arena.allocator();
        const m = std.json.parseFromSliceLeaky(JManifest, a, texts.manifest, .{ .allocate = .alloc_always }) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return refuse(diag, error.ManifestSyntax, "glm trunk kernels: manifest does not parse ({t})", .{e}),
        };
        if (!std.mem.eql(u8, m.format, format)) return refuse(diag, error.ManifestFormat, "glm trunk kernels: format \"{s}\" is not " ++ format, .{m.format});
        try kset.adoptHeaders(Header, &texts.headers, m.headers, "glm trunk kernels", diag);
        for (m.headers) |h| {
            const id = std.meta.stringToEnum(Header, h.id).?;
            if (!std.mem.eql(u8, h.file, headerFile(id))) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: header {t} is file \"{s}\", not {s}", .{ id, h.file, headerFile(id) });
        }
        var tally: kset.Tally(Kernel) = .{};
        for (m.kernels) |jk| {
            const k = try tally.admit(jk.name, "glm trunk kernels", diag);
            reg.entries[@backingInt(k)] = try adoptKernel(a, texts, k, jk, diag);
        }
        try tally.done("glm trunk kernels", diag);
        return reg;
    }

    pub fn deinit(self: *Registry) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const Registry, k: Kernel) *const Entry {
        return &self.entries[@backingInt(k)];
    }

    /// `inst` of `k`, refused by name when the manifest does not register it.
    pub fn instance(self: *const Registry, k: Kernel, inst: Instance, diag: ?*Diag) Refusal!Instance {
        if (!self.get(k).registered(inst)) return refuse(diag, error.InstanceNotRegistered, "glm trunk kernels: {t} is not registered at K {d}, H {d}, N {d}", .{ k, inst.k, inst.hidden, inst.inter });
        return inst;
    }

    /// Builds every kernel's mlx object on `stream`, once; the objects reach Metal at their first launch.
    pub fn bind(self: *const Registry, stream: mlx.mlx_stream, diag: ?*Diag) Refusal!Bound {
        if (!mlx.streamIsGpu(stream)) return refuse(diag, error.NotGpuStream, "glm trunk kernels: bind needs a GPU stream", .{});
        var b: Bound = .{ .reg = self, .stream = stream, .kernels = @splat(.{}) };
        errdefer b.deinit();
        for (&self.entries, 0..) |*e, i| {
            var in_names: [max_inputs][*:0]const u8 = undefined;
            var out_names: [max_outputs][*:0]const u8 = undefined;
            for (e.inputs, 0..) |arg, n| in_names[n] = arg.name.ptr;
            for (e.outputs, 0..) |arg, n| out_names[n] = arg.name.ptr;
            // Zero-copy KV cache kernels read slices of preallocated KV buffers directly;
            // setting `ensure_row_contiguous = false` prevents `mlxlc_apply` from copying the entire KV prefix.
            const ensure_contig = e.kernel != .glm_moe_dsa_idx_score and e.kernel != .glm_moe_dsa_sdpa_idx and e.kernel != .glm_moe_dsa_attn_qk_nax and e.kernel != .glm_moe_dsa_attn_pv_nax;
            b.kernels[i] = kset.newKernel(@tagName(e.kernel), in_names[0..e.inputs.len], out_names[0..e.outputs.len], e.source.ptr, e.header_text.ptr, ensure_contig) orelse
                return refuse(diag, error.KernelCreateFailed, "glm trunk kernels: mlx_fast_metal_kernel_new({t}) failed", .{e.kernel});
        }
        return b;
    }
};

/// One launch's geometry: the grid (threads), the threadgroup, the template values in the entry's order (ints; `T` a
/// dtype), the output's shape and dtype.
pub const LaunchConfig = struct {
    grid: [3]u32,
    threadgroup: [3]u32,
    ints: [max_template]i32 = @splat(0),
    dtype: mlx.mlx_dtype = .float32,
    n_out: usize = 1,
    out_ranks: [max_outputs]usize = @splat(0),
    out_shapes: [max_outputs][4]c_int = @splat(@splat(0)),
    out_dtypes: [max_outputs]mlx.mlx_dtype = @splat(.float32),
};

/// The top-k's launch: one threadgroup of 1024 threads per row, `K` = `k`, the int32 ids `[1, rows, k]` (the
/// one-buffer form, `rows_form` false) or `[rows, k]` (the rows form).
pub fn topkLaunch(rows: u32, k: u32, rows_form: bool) LaunchConfig {
    var c: LaunchConfig = .{ .grid = .{ 1024, rows, 1 }, .threadgroup = .{ 1024, 1, 1 } };
    c.ints[0] = @intCast(k);
    c.out_dtypes[0] = .int32;
    if (rows_form) {
        c.out_ranks[0] = 2;
        c.out_shapes[0] = .{ @intCast(rows), @intCast(k), 0, 0 };
    } else {
        c.out_ranks[0] = 3;
        c.out_shapes[0] = .{ 1, @intCast(rows), @intCast(k), 0 };
    }
    return c;
}

/// The parallel selection's blocks over `n` scores: `block` consecutive scores each (a multiple of 1024: a thread of
/// the block's 1024 holds `block / 1024` of them), at most 32 blocks (a level's threadgroup reads every block's counts).
pub const SelectGeometry = struct {
    n: u32,
    block: u32,
    blocks: u32,

    pub fn of(n: u32) SelectGeometry {
        const block = @max(8192, std.mem.alignForward(u32, (n + 31) / 32, 1024));
        return .{ .n = n, .block = block, .blocks = (n + block - 1) / block };
    }

    /// A launch's `params` at radix level `level` (the plan and the compaction read no level).
    pub fn params(geo: SelectGeometry, level: u32) [8]i32 {
        return .{ @intCast(geo.n), @intCast(geo.block), @intCast(level), @intCast(geo.blocks), 0, 0, 0, 0 };
    }
};

/// The selection's radix levels over the 32-bit order key, 8 bits each.
pub const select_levels = 4;
/// A block's counts at one level: its scores at each digit or above, then those above the level's prefix.
pub const select_block_counts = 257;
/// The words of state after a level's counts and after the plan's blocks.
pub const select_state_words = 8;

/// One launch of the parallel selection over `geo` at top `k`: a level and the compaction run one threadgroup of
/// 1024 threads per block, the plan one threadgroup, the rank one simdgroup per kept score; the int32 ids `[1, k]`.
pub fn selectLaunch(kern: Kernel, geo: SelectGeometry, k: u32) LaunchConfig {
    var c: LaunchConfig = .{ .grid = .{ geo.blocks * 1024, 1, 1 }, .threadgroup = .{ 1024, 1, 1 } };
    c.ints[0] = @intCast(k);
    c.out_ranks[0] = 1;
    c.out_dtypes[0] = .uint32;
    switch (kern) {
        .glm_moe_dsa_sel_part => c.out_shapes[0][0] = @intCast(geo.blocks * select_block_counts + select_state_words),
        .glm_moe_dsa_sel_plan => {
            c.grid[0] = 1024;
            c.out_shapes[0][0] = @intCast(2 * geo.blocks + select_state_words);
        },
        .glm_moe_dsa_sel_take => {
            c.out_shapes[0][0] = @intCast(k);
            c.out_dtypes[0] = .uint64;
        },
        .glm_moe_dsa_sel_rank => {
            c.grid[0] = 32 * k;
            c.out_ranks[0] = 2;
            c.out_shapes[0] = .{ 1, @intCast(k), 0, 0 };
            c.out_dtypes[0] = .int32;
        },
        else => unreachable,
    }
    return c;
}

/// The head sum's launch over `n` keys: one simdgroup (a lane per head) per four keys; the f32 scores `[1, 1, 1, n]`.
pub fn headSumLaunch(heads: u32, n: u32) LaunchConfig {
    var c: LaunchConfig = .{ .grid = .{ 32 * ((n + 3) / 4), 1, 1 }, .threadgroup = .{ 1024, 1, 1 } };
    c.ints[0] = @intCast(heads);
    c.out_ranks[0] = 4;
    c.out_shapes[0] = .{ 1, 1, 1, @intCast(n) };
    return c;
}

/// The fused router's logits launch over `experts` rows of `hidden`: one threadgroup of 8 simdgroups per four rows, `T`
/// = `dt`, `H`, `N`, `K`; the f32 logits `[1, experts]`.
pub fn routerGemvLaunch(k: u32, hidden: u32, experts: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(hidden % 1024 == 0 and experts % 4 == 0 and hidden >= 16 * experts);
    var c: LaunchConfig = .{ .grid = .{ 256 * (experts / 4), 1, 1 }, .threadgroup = .{ 256, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(experts);
    c.ints[3] = @intCast(k);
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ 1, @intCast(experts), 0, 0 };
    return c;
}

/// The fused router's choice: one threadgroup of `experts` threads; the int32 ids and the f32 weights, `[1, k]` each.
pub fn routerPickLaunch(k: u32, hidden: u32, experts: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(experts % 32 == 0 and experts >= 32 and experts <= 1024 and k >= 1 and k <= 32);
    var c: LaunchConfig = .{ .grid = .{ experts, 1, 1 }, .threadgroup = .{ experts, 1, 1 }, .dtype = dt, .n_out = 2 };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(experts);
    c.ints[3] = @intCast(k);
    c.out_ranks[0] = 2;
    c.out_ranks[1] = 2;
    c.out_shapes[0] = .{ 1, @intCast(k), 0, 0 };
    c.out_shapes[1] = .{ 1, @intCast(k), 0, 0 };
    c.out_dtypes[0] = .int32;
    c.out_dtypes[1] = .float32;
    return c;
}

/// The combine's launch: one thread per token and 4 hidden values (`hidden` a multiple of 4), `T` = `dt`, `H` =
/// `hidden`, `K` = `k`; the output `[n, hidden]` in `dt`.
pub fn combineLaunch(n: u32, k: u32, hidden: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(hidden % 4 == 0);
    const h4 = hidden / 4;
    var c: LaunchConfig = .{ .grid = .{ h4, n, 1 }, .threadgroup = .{ @min(h4, 256), 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(n), @intCast(hidden), 0, 0 };
    return c;
}

/// The fused gate/up launch: one simdgroup per (slot, 4 intermediate rows), the slots the `k` routed experts and the
/// shared one; `T` = `dt`, `H`, `N`, `K`; the output `[k + 1, inter]` in `dt`.
pub fn decUpLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(hidden % 512 == 0 and inter % 8 == 0);
    var c: LaunchConfig = .{ .grid = .{ 32 * (inter / 4) * (k + 1), 1, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(k + 1), @intCast(inter), 0, 0 };
    return c;
}

/// The fused down launch: one simdgroup per 4 hidden values; the output `[1, hidden]` in `dt`.
pub fn decDownLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(inter % 512 == 0 and hidden % 8 == 0);
    var c: LaunchConfig = .{ .grid = .{ 32 * (hidden / 4), 1, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ 1, @intCast(hidden), 0, 0 };
    return c;
}

/// Multi-row bit-exact head sum launch over `rows` x `n` keys: `out` [1, rows, n] f32.
pub fn headSumMrLaunch(heads: u32, rows: u32, n: u32) LaunchConfig {
    var c: LaunchConfig = .{ .grid = .{ 32 * ((n + 3) / 4), rows, 1 }, .threadgroup = .{ 1024, 1, 1 } };
    c.ints[0] = @intCast(heads);
    c.out_ranks[0] = 3;
    c.out_shapes[0] = .{ 1, @intCast(rows), @intCast(n), 0 };
    return c;
}

/// Fused input attention projections (`q_a + kv_a(lat,pe) [+ wk + weights_proj]`) for `rows` in 2..16 (TG=256: zero-barrier L1 for <=4, TG SRAM for >4).
pub fn vqmvInLaunch(rows: u32, n_qa: u32, n_lat: u32, n_pe: u32, n_wk: u32, n_wp: u32, has_idx: bool, dt: mlx.mlx_dtype) LaunchConfig {
    const n_tot = n_qa + n_lat + n_pe + (if (has_idx) n_wk + n_wp else 0);
    std.debug.assert(n_tot % 2 == 0);
    var c: LaunchConfig = .{ .grid = .{ 256 * ((n_tot + 15) / 16), 1, 1 }, .threadgroup = .{ 256, 1, 1 }, .dtype = dt, .n_out = 5 };
    c.ints[1] = @intCast(rows);
    c.out_dtypes = .{ dt, dt, dt, dt, dt };
    c.out_ranks = .{ 2, 2, 4, 2, 2 };
    c.out_shapes = .{
        .{ @intCast(rows), @intCast(n_qa), 0, 0 },
        .{ @intCast(rows), @intCast(n_lat), 0, 0 },
        .{ 1, 1, @intCast(rows), @intCast(n_pe) },
        .{ if (has_idx) @intCast(rows) else 1, if (has_idx) @intCast(n_wk) else 1, 0, 0 },
        .{ if (has_idx) @intCast(rows) else 1, if (has_idx) @intCast(n_wp) else 1, 0, 0 },
    };
    return c;
}

/// Fused `q_b (+ optional wq_b)` scattering directly into `q_nope [rows, heads, nope]`, `q_pe [1, heads, rows, rope]`,
/// and `iq [1, iheads, rows, ihd]` for `rows` in 2..16 (TG=256: zero-barrier L1 for <=4, TG SRAM for >4).
pub fn vqmvQbLaunch(rows: u32, heads: u32, nope: u32, rope: u32, iheads: u32, ihd: u32, has_idx: bool, dt: mlx.mlx_dtype) LaunchConfig {
    const n_tot = heads * (nope + rope) + (if (has_idx) iheads * ihd else 0);
    std.debug.assert(n_tot % 2 == 0);
    var c: LaunchConfig = .{ .grid = .{ 256 * ((n_tot + 15) / 16), 1, 1 }, .threadgroup = .{ 256, 1, 1 }, .dtype = dt, .n_out = 3 };
    c.ints[1] = @intCast(rows);
    c.out_dtypes = .{ dt, dt, dt, dt, dt };
    c.out_ranks = .{ 3, 4, 4, 0, 0 };
    c.out_shapes = .{
        .{ @intCast(rows), @intCast(heads), @intCast(nope), 0 },
        .{ 1, @intCast(heads), @intCast(rows), @intCast(rope) },
        .{ 1, if (has_idx) @intCast(iheads) else 1, if (has_idx) @intCast(rows) else 1, if (has_idx) @intCast(ihd) else 1 },
        .{ 0, 0, 0, 0 },
        .{ 0, 0, 0, 0 },
    };
    return c;
}

/// The verify's projection of `rows` rows over an `[n, h]` weight (TG=256: zero-barrier L1 for <=4, TG SRAM for >4, optional res add).
pub fn vqmvLaunch(rows: u32, n: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(n % 8 == 0);
    var c: LaunchConfig = .{ .grid = .{ 256 * ((n + 15) / 16), 1, 1 }, .threadgroup = .{ 256, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(rows);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(n), 0, 0 };
    return c;
}

/// 3D batched multi-head 4-bit affine projection (`embed_q`, `unembed_out`): `rows` rows across `heads` heads.
pub fn vqmv3dLaunch(rows: u32, heads: u32, n: u32, out_rm: bool, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(n % 8 == 0);
    const nr: u32 = if (rows <= 4) 4 else if (rows <= 8) 2 else 1;
    var c: LaunchConfig = .{ .grid = .{ 32 * (n / nr), heads, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(rows);
    c.out_dtypes[0] = dt;
    if (out_rm) {
        c.out_ranks[0] = 3;
        c.out_shapes[0] = .{ @intCast(rows), @intCast(heads), @intCast(n), 0 };
    } else {
        c.out_ranks[0] = 4;
        c.out_shapes[0] = .{ 1, @intCast(heads), @intCast(rows), @intCast(n) };
    }
    return c;
}

/// Multi-row router logits launch (`rows` in 1..16): 2 output rows per TG (128 TGs at N=256).
pub fn routerGemvMrLaunch(rows: u32, k: u32, hidden: u32, experts: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 16 and hidden % 1024 == 0 and experts % 2 == 0);
    var c: LaunchConfig = .{ .grid = .{ 256 * (experts / 2), 1, 1 }, .threadgroup = .{ 256, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(experts);
    c.ints[3] = @intCast(k);
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(experts), 0, 0 };
    return c;
}

/// Multi-row router pick launch (`rows` in 1..65535): `grid.y = rows`.
pub fn routerPickRowsLaunch(rows: u32, k: u32, hidden: u32, experts: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 65535 and experts % 32 == 0 and experts >= 32 and experts <= 1024 and k >= 1 and k <= 32);
    var c: LaunchConfig = .{ .grid = .{ experts, rows, 1 }, .threadgroup = .{ experts, 1, 1 }, .dtype = dt, .n_out = 2 };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(experts);
    c.ints[3] = @intCast(k);
    c.out_ranks[0] = 2;
    c.out_ranks[1] = 2;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(k), 0, 0 };
    c.out_shapes[1] = .{ @intCast(rows), @intCast(k), 0, 0 };
    c.out_dtypes[0] = .int32;
    c.out_dtypes[1] = .float32;
    return c;
}

/// GPU index prep for zero-sync resident prefill MoE: produces `(rhs, row_map, inv)` `[m]` uint32 from `(order, slots)`.
pub fn moePrepLaunch(m: u32, k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(m >= 1 and k >= 1);
    const tg: u32 = 256;
    const grid_x: u32 = ((m + tg - 1) / tg) * tg;
    var c: LaunchConfig = .{ .grid = .{ grid_x, 1, 1 }, .threadgroup = .{ tg, 1, 1 }, .dtype = dt, .n_out = 3 };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes = .{ .uint32, .uint32, .uint32, .uint32, .uint32 };
    c.out_ranks = .{ 1, 1, 1, 0, 0 };
    c.out_shapes[0] = .{ @intCast(m), 0, 0, 0 };
    c.out_shapes[1] = .{ @intCast(m), 0, 0, 0 };
    c.out_shapes[2] = .{ @intCast(m), 0, 0, 0 };
    return c;
}

/// Bit-exact fused prefill MoE combine + shared MLP + residual add (`out` `[n, hidden]` in `dt`).
pub fn prefillCombineLaunch(n: u32, k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(n >= 1 and hidden % 4 == 0);
    const h4: u32 = hidden / 4;
    const tg: u32 = @min(h4, 256);
    var c: LaunchConfig = .{ .grid = .{ h4, n, 1 }, .threadgroup = .{ tg, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(n), @intCast(hidden), 0, 0 };
    return c;
}

/// Multi-row deduplicated resident fused gate/up launch (`rows` in 2..16, TG=64 split-SG, half-unpacked NR=2, G <= 4): `out` [rows * (k + 1), inter].
pub fn decUpMrLaunch(rows: u32, k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 2 and rows <= 16 and rows * k <= 128 and hidden % 512 == 0 and inter % 8 == 0);
    const n_shared = (rows + 3) / 4;
    const slots = rows * k + n_shared;
    var c: LaunchConfig = .{ .grid = .{ 64 * (inter / 2) * slots, 1, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(rows * (k + 1)), @intCast(inter), 0, 0 };
    return c;
}

/// Expert-major deduplicated resident fused down launch (`rows` in 1..16, TG=64 zero-barrier, half-unpacked NR=2): writes L2-resident `part` [rows * (k + 1), hidden].
pub fn decDownMrLaunch(rows: u32, k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 16 and rows * k <= 128 and inter % 512 == 0 and hidden % 8 == 0);
    const n_shared = (rows + 3) / 4;
    const slots = rows * k + n_shared;
    var c: LaunchConfig = .{ .grid = .{ 32 * (hidden / 2) * slots, 1, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(rows * (k + 1)), @intCast(hidden), 0, 0 };
    return c;
}

/// Exact L2 combine + shared add after `decDownMrLaunch` (`rows` in 1..16): `out` [rows, hidden].
pub fn decCombLaunch(rows: u32, k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 16 and hidden % 4 == 0);
    const h4: u32 = hidden / 4;
    const tg: u32 = @min(h4, 256);
    var c: LaunchConfig = .{ .grid = .{ h4, rows, 1 }, .threadgroup = .{ tg, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(hidden), 0, 0 };
    return c;
}

/// MTP layer routed-only 1-row split-SG fused up launch: `out` [k, inter].
pub fn mtpUpLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(hidden % 512 == 0 and inter % 8 == 0);
    var c: LaunchConfig = .{ .grid = .{ 64 * (inter / 4) * k, 1, 1 }, .threadgroup = .{ 64, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ @intCast(k), @intCast(inter), 0, 0 };
    return c;
}

/// MTP layer routed-only 1-row fused down+combine launch: `out` [1, hidden].
pub fn mtpDownLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(inter % 512 == 0 and hidden % 8 == 0);
    var c: LaunchConfig = .{ .grid = .{ 32 * k * (hidden / 4), 1, 1 }, .threadgroup = .{ 32 * k, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(hidden);
    c.ints[2] = @intCast(inter);
    c.ints[3] = @intCast(k);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 2;
    c.out_shapes[0] = .{ 1, @intCast(hidden), 0, 0 };
    return c;
}

/// Single-pass exact FP32 zero-copy sparse MLA decode launch (`rows` in 1..8): `out` [rows, heads, kv_lora] in `dt`.
pub fn sdpaIdxLaunch(rows: u32, heads: u32, kv_lora: u32, rope_dim: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 8 and kv_lora % 32 == 0 and rope_dim % 32 == 0);
    var c: LaunchConfig = .{ .grid = .{ 1024 * heads, rows, 1 }, .threadgroup = .{ 1024, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(kv_lora);
    c.ints[2] = @intCast(rope_dim);
    c.ints[3] = @intCast(heads);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 3;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(heads), @intCast(kv_lora), 0 };
    return c;
}

/// Bit-exact zero-copy Metal 4 NAX sparse MLA QK+PE launch (`rows` in 1..8, `k_sel` multiple of 32): `scores` [rows, heads, k_sel].
pub fn attnQkNaxLaunch(rows: u32, heads: u32, kv_lora: u32, rope_dim: u32, k_sel: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 8 and heads % 32 == 0 and k_sel % 32 == 0 and kv_lora % 256 == 0 and rope_dim == 64);
    var c: LaunchConfig = .{ .grid = .{ 128 * (heads / 32) * (k_sel / 32), rows, 1 }, .threadgroup = .{ 128, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(kv_lora);
    c.ints[2] = @intCast(rope_dim);
    c.ints[3] = @intCast(heads);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 3;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(heads), @intCast(k_sel), 0 };
    return c;
}

/// Bit-exact zero-copy Metal 4 NAX sparse MLA PV launch (`rows` in 1..8): `out` [rows, heads, kv_lora].
pub fn attnPvNaxLaunch(rows: u32, heads: u32, kv_lora: u32, rope_dim: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 8 and heads == 64 and kv_lora % 32 == 0);
    var c: LaunchConfig = .{ .grid = .{ 128 * (kv_lora / 32), rows, 1 }, .threadgroup = .{ 128, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(kv_lora);
    c.ints[2] = @intCast(rope_dim);
    c.ints[3] = @intCast(heads);
    c.out_dtypes[0] = dt;
    c.out_ranks[0] = 3;
    c.out_shapes[0] = .{ @intCast(rows), @intCast(heads), @intCast(kv_lora), 0 };
    return c;
}

/// Multi-row bf16 NAX indexer scorer launch (`rows` in 1..8): `scores` [1, rows, nkeys] f32.
pub fn idxScoreLaunch(rows: u32, idx_heads: u32, nkeys: u32, dt: mlx.mlx_dtype) LaunchConfig {
    std.debug.assert(rows >= 1 and rows <= 8 and nkeys > 0);
    const ntiles: u32 = (nkeys + 15) / 16;
    const nranges: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (ntiles + 3) / 4));
    var c: LaunchConfig = .{ .grid = .{ @as(u32, 128) * nranges * rows, 1, 1 }, .threadgroup = .{ 128, 1, 1 }, .dtype = dt };
    c.ints[1] = @intCast(idx_heads);
    c.out_dtypes[0] = .float32;
    c.out_ranks[0] = 3;
    c.out_shapes[0] = .{ 1, @intCast(rows), @intCast(nkeys), 0 };
    return c;
}

/// The split-SG expert-major up launch: TG = 64 (SG 0 = gate, SG 1 = up) per (slot, 4 intermediate rows).
pub fn decUpEmLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    var c = decUpLaunch(k, hidden, inter, dt);
    c.grid = .{ 64 * (inter / 4) * (k + 1), 1, 1 };
    return c;
}

/// The expert-major down launch: one threadgroup of k + 1 simdgroups per 4 hidden values (a slot a simdgroup); the
/// output `[1, hidden]` in `dt`.
pub fn decDownEmLaunch(k: u32, hidden: u32, inter: u32, dt: mlx.mlx_dtype) LaunchConfig {
    var c = decDownLaunch(k, hidden, inter, dt);
    c.grid = .{ 32 * (k + 1) * (hidden / 4), 1, 1 };
    c.threadgroup = .{ 32 * (k + 1), 1, 1 };
    return c;
}

pub const Prepared = kset.Prepared(Kernel);

/// The kernels built on one GPU stream (`Registry.bind`); freed after that stream has drained: `apply` builds a
/// launch's mlx config for one launch (the routes' geometry varies per call), `observe` installs the profile hook's
/// launch probe.
pub const Bound = kset.BoundOf(@This());

/// `cfg` as the mlx launch (`Bound.prepare`): the entry's template parameters in its order, `T` the config's dtype.
pub fn launchOf(reg: *const Registry, k: Kernel, cfg: *const LaunchConfig, shapes: *[max_outputs][]const c_int, template: *[16]kset.TemplateArg) kset.Launch {
    const e = reg.get(k);
    for (e.template, template[0..e.template.len], 0..) |name, *t, i| t.* = .{ .name = name, .value = if (std.mem.eql(u8, name, "T")) .{ .dtype = cfg.dtype } else .{ .int = cfg.ints[i] } };
    for (0..cfg.n_out) |i| shapes[i] = cfg.out_shapes[i][0..cfg.out_ranks[i]];
    return .{ .grid = cfg.grid, .threadgroup = cfg.threadgroup, .out_shapes = shapes[0..cfg.n_out], .out_dtypes = cfg.out_dtypes[0..cfg.n_out], .template = template[0..e.template.len] };
}

/// The load's kernel set over this registry (`sdk_ext.kernels.KernelSet`).
pub const Set = kset.KernelSet(@This()).Set;

/// Device tests: the set on GPU stream `s` (a refusal printed by name).
pub fn openForTest(a: Allocator, s: mlx.mlx_stream) !*Set {
    var diag: Diag = .{};
    return Set.init(a, .{ .device = .{ .stream = s } }, &diag) catch |e| {
        std.debug.print("glm trunk kernels refused: {s}\n", .{diag.message()});
        return e;
    };
}

// ── Manifest adoption (once, at init) ──

const JText = struct { id: []const u8 = "", file: []const u8, sha256: []const u8, bytes: u64 };
const JArg = struct { name: []const u8, dtype: []const u8 };
const JInstance = struct { K: u32, H: u32 = 0, N: u32 = 0 };
const JKernel = struct {
    name: []const u8,
    family: []const u8,
    source: JText,
    headers: []const []const u8,
    inputs: []const JArg,
    outputs: []const JArg,
    template: []const []const u8,
    threadgroup: [3]u32,
    instances: []const JInstance,
    checks: []const []const u8,
};
const JManifest = struct { format: []const u8, headers: []const JText, kernels: []const JKernel };

fn parseDtype(s: []const u8, k: Kernel, diag: ?*Diag) Refusal!?mlx.mlx_dtype {
    if (std.mem.eql(u8, s, "T")) return null;
    return std.meta.stringToEnum(mlx.mlx_dtype, s) orelse refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: unknown dtype \"{s}\"", .{ k, s });
}

fn adoptArgs(a: Allocator, js: []const JArg, max: usize, k: Kernel, diag: ?*Diag) (Refusal || Allocator.Error)![]const Arg {
    if (js.len == 0 or js.len > max) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: {d} arguments", .{ k, js.len });
    const out = try a.alloc(Arg, js.len);
    for (js, out, 0..) |j, *o, i| {
        for (js[0..i]) |prev| if (std.mem.eql(u8, prev.name, j.name)) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: argument {s} twice", .{ k, j.name });
        o.* = .{ .name = try a.dupeSentinel(u8, j.name, 0), .dtype = try parseDtype(j.dtype, k, diag) };
    }
    return out;
}

fn adoptKernel(a: Allocator, texts: *const Texts, k: Kernel, j: JKernel, diag: ?*Diag) (Refusal || Allocator.Error)!Entry {
    const source = texts.sources[@backingInt(k)];
    try kset.checkText(source, j.source.sha256, j.source.bytes, "glm trunk kernels", @tagName(k), diag);
    if (j.headers.len > max_headers) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: {d} headers", .{ k, j.headers.len });
    const headers = try a.alloc(Header, j.headers.len);
    var hbytes: usize = 0;
    for (j.headers, headers) |name, *o| {
        o.* = std.meta.stringToEnum(Header, name) orelse return refuse(diag, error.UnknownHeader, "glm trunk kernels: {t}: header \"{s}\"", .{ k, name });
        hbytes += texts.headers[@backingInt(o.*)].len;
    }
    const htext = try a.allocSentinel(u8, hbytes, 0);
    var at: usize = 0;
    for (headers) |h| {
        const t = texts.headers[@backingInt(h)];
        @memcpy(htext[at..][0..t.len], t);
        at += t.len;
    }
    const family = std.meta.stringToEnum(Family, j.family) orelse return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: family \"{s}\"", .{ k, j.family });
    if (family != familyOf(k)) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: family {t}, not {t}", .{ k, family, familyOf(k) });
    const tg = j.threadgroup;
    if (tg[0] == 0 or tg[1] == 0 or tg[2] == 0 or @as(u64, tg[0]) * tg[1] * tg[2] > 1024) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: threadgroup {d}x{d}x{d}", .{ k, tg[0], tg[1], tg[2] });
    if (j.template.len == 0 or j.template.len > max_template) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: {d} template parameters", .{ k, j.template.len });
    const template = try a.alloc([:0]const u8, j.template.len);
    for (j.template, template) |t, *o| o.* = try a.dupeSentinel(u8, t, 0);
    // The instantiations are the ones this build serves, as they are (`topk_instances`, `combine_instances`).
    const served: []const Instance = switch (family) {
        .topk => &topk_instances,
        .combine => &combine_instances,
        .fused => &fused_instances,
        .select => &topk_instances,
        .score, .idx_score => &score_instances,
        .router => &router_instances,
        .verify => &verify_instances,
        .verify3d => &verify3d_instances,
        .attn => &attn_instances,
    };
    const inst = try a.alloc(Instance, j.instances.len);
    for (j.instances, inst) |ji, *o| o.* = .{ .k = ji.K, .hidden = ji.H, .inter = ji.N };
    if (inst.len != served.len or !for (inst, served) |x, y| {
        if (!std.meta.eql(x, y)) break false;
    } else true) return refuse(diag, error.InstancesNotServed, "glm trunk kernels: {t}: the manifest registers {d} instantiations, not the {d} this build serves", .{ k, inst.len, served.len });
    var checks: std.EnumSet(Check) = .empty;
    for (j.checks) |c| checks.insert(std.meta.stringToEnum(Check, c) orelse return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: check \"{s}\"", .{ k, c }));
    if (!checks.contains(.compile)) return refuse(diag, error.SchemaInvalid, "glm trunk kernels: {t}: no compile check", .{k});
    return .{
        .kernel = k,
        .family = family,
        .source = source,
        .headers = headers,
        .header_text = htext,
        .text_sha256 = kset.hexSha(j.source.sha256).?,
        .inputs = try adoptArgs(a, j.inputs, max_inputs, k, diag),
        .outputs = try adoptArgs(a, j.outputs, max_outputs, k, diag),
        .template = template,
        .threadgroup = tg,
        .instances = inst,
        .checks = checks,
    };
}

// ── Tests (host only: nothing here creates an MLX array or kernel) ──

const testing = std.testing;
const shaHex = kset.shaHex;

fn initOrPrint(texts: *const Texts, pin: []const u8) !Registry {
    var diag: Diag = .{};
    return Registry.init(testing.allocator, texts, pin, &diag) catch |e| {
        std.debug.print("glm trunk kernels refused: {s}\n", .{diag.message()});
        return e;
    };
}

test "glm trunk kernels: the embedded manifest is the pinned one; the top-k and the combine at the instantiations this build serves" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    var reg = try initOrPrint(&embedded, manifest_sha256);
    defer reg.deinit();
    for (reg.entries, 0..) |e, i| {
        try testing.expectEqual(@as(Kernel, @fromBackingInt(@intCast(i))), e.kernel);
        try testing.expect(e.checks.contains(.compile));
    }
    for (topk_kernels, 0..) |k, rows| {
        const e = reg.get(k);
        try testing.expectEqual(Family.topk, e.family);
        // the one-buffer form reads `scores`; the rows form one input per row; both `params` last
        try testing.expectEqual(@as(usize, @max(rows, 1) + 1), e.inputs.len);
        try testing.expectEqualStrings("params", e.inputs[e.inputs.len - 1].name);
        try testing.expectEqualStrings("", e.header_text);
        for (topk_instances) |inst| _ = try reg.instance(k, inst, null);
    }
    try testing.expectEqual(Kernel.glm_moe_dsa_topk_rows3, topkRowsKernel(3));
    const c = reg.get(.glm_moe_dsa_combine);
    try testing.expectEqual(@as(usize, max_combine_parts + 2), c.inputs.len);
    try testing.expect(c.inputs[0].dtype == null and c.outputs[0].dtype == null);
    try testing.expectEqualStrings("#pragma METAL fp contract(off)\n", c.header_text);
    try testing.expectEqual(@as(usize, 3), c.template.len);
    try testing.expect(registersTopk(2048) and registersTopk(8) and !registersTopk(1024));
    for (select_kernels) |k| {
        try testing.expectEqual(Family.select, reg.get(k).family);
        try testing.expectEqualStrings(embedded.headers[@backingInt(Header.sel)], reg.get(k).header_text);
        for (topk_instances) |inst| _ = try reg.instance(k, inst, null);
    }
    try testing.expect(registersScore(32) and !registersScore(4) and !registersScore(64));
    _ = try reg.instance(.glm_moe_dsa_idx_sum, .{ .k = 32 }, null);
    try testing.expect(registersCombine(8, 6144) and registersCombine(8, 128) and !registersCombine(6, 6144));
    var diag: Diag = .{};
    try testing.expectError(error.InstanceNotRegistered, reg.instance(.glm_moe_dsa_combine, .{ .k = 8, .hidden = 5120 }, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "glm_moe_dsa_combine is not registered at K 8, H 5120") != null);
}

test "glm trunk kernels: a tampered text or header, another pin, an unknown kernel or other instantiations are refused by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    var diag: Diag = .{};
    {
        const bad = try a.dupeSentinel(u8, embedded.sources[@backingInt(Kernel.glm_moe_dsa_topk_rows5)], 0);
        defer a.free(bad);
        bad[bad.len / 2] ^= 0x20;
        var texts = embedded;
        texts.sources[@backingInt(Kernel.glm_moe_dsa_topk_rows5)] = bad;
        try testing.expectError(error.TextSha256Mismatch, Registry.init(a, &texts, manifest_sha256, &diag));
        try testing.expect(std.mem.indexOf(u8, diag.message(), "glm_moe_dsa_topk_rows5") != null);
    }
    {
        const bad = try a.dupeSentinel(u8, embedded.headers[@backingInt(Header.fp_contract_off)], 0);
        defer a.free(bad);
        bad[0] ^= 0x01;
        var texts = embedded;
        texts.headers[@backingInt(Header.fp_contract_off)] = bad;
        try testing.expectError(error.TextSha256Mismatch, Registry.init(a, &texts, manifest_sha256, &diag));
        try testing.expect(std.mem.indexOf(u8, diag.message(), "fp_contract_off") != null);
    }
    try testing.expectError(error.ManifestNotPinned, Registry.init(a, &embedded, &(@as([64]u8, @splat('0'))), &diag));
    const Case = struct { needle: []const u8, repl: []const u8, err: Refusal, names: []const u8 };
    for ([_]Case{
        .{ .needle = "\"name\":\"glm_moe_dsa_combine\"", .repl = "\"name\":\"glm_moe_dsa_combine2\"", .err = error.UnknownKernel, .names = "glm_moe_dsa_combine2" },
        .{ .needle = "\"name\":\"glm_moe_dsa_topk_rows8\"", .repl = "\"name\":\"glm_moe_dsa_topk_rows7\"", .err = error.DuplicateKernel, .names = "glm_moe_dsa_topk_rows7 listed twice" },
        .{ .needle = "\"format\":\"mlx-stream-glm-trunk-kernels-v1\"", .repl = "\"format\":\"mlx-stream-glm-trunk-kernels-v2\"", .err = error.ManifestFormat, .names = "v2" },
        .{ .needle = "\"instances\":[{\"H\":6144,\"K\":8},{\"H\":128,\"K\":8}]", .repl = "\"instances\":[{\"H\":6144,\"K\":8}]", .err = error.InstancesNotServed, .names = "glm_moe_dsa_combine: the manifest registers 1" },
        .{ .needle = "\"template\":[\"T\",\"H\",\"K\"],\"threadgroup\":[256,1,1]", .repl = "\"template\":[\"T\",\"H\",\"K\"],\"threadgroup\":[2048,1,1]", .err = error.SchemaInvalid, .names = "threadgroup 2048x1x1" },
    }) |c| {
        try testing.expectEqual(@as(usize, 1), std.mem.count(u8, embedded.manifest, c.needle));
        const m = try std.mem.replaceOwned(u8, a, embedded.manifest, c.needle, c.repl);
        defer a.free(m);
        var texts = embedded;
        texts.manifest = m;
        try testing.expectError(c.err, Registry.init(a, &texts, &shaHex(m), &diag));
        testing.expect(std.mem.indexOf(u8, diag.message(), c.names) != null) catch |e| {
            std.debug.print("want \"{s}\" in \"{s}\"\n", .{ c.names, diag.message() });
            return e;
        };
    }
}

test "glm trunk kernels: the launches the routes and the self-check share" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const t = topkLaunch(3, 2048, true);
    try testing.expectEqual([3]u32{ 1024, 3, 1 }, t.grid);
    try testing.expectEqualSlices(c_int, &.{ 3, 2048 }, t.out_shapes[0][0..t.out_ranks[0]]);
    const one = topkLaunch(5, 8, false);
    try testing.expectEqualSlices(c_int, &.{ 1, 5, 8 }, one.out_shapes[0][0..one.out_ranks[0]]);
    const c = combineLaunch(3, 8, 6144, .bfloat16);
    try testing.expectEqual([3]u32{ 1536, 3, 1 }, c.grid);
    try testing.expectEqual([3]u32{ 256, 1, 1 }, c.threadgroup);
    try testing.expectEqualSlices(c_int, &.{ 3, 6144 }, c.out_shapes[0][0..c.out_ranks[0]]);
    try testing.expectEqual([3]u32{ 32, 1, 1 }, combineLaunch(1, 8, 128, .bfloat16).threadgroup);
    // The selection's blocks: 8,192 scores each until 32 of them, then wider (a multiple of 1024).
    try testing.expectEqual(SelectGeometry{ .n = 2049, .block = 8192, .blocks = 1 }, SelectGeometry.of(2049));
    try testing.expectEqual(SelectGeometry{ .n = 131072, .block = 8192, .blocks = 16 }, SelectGeometry.of(131072));
    try testing.expectEqual(SelectGeometry{ .n = 262145, .block = 9216, .blocks = 29 }, SelectGeometry.of(262145));
    const g1m = SelectGeometry.of(1 << 20);
    try testing.expectEqual(@as(u32, 32), g1m.blocks);
    try testing.expectEqual([3]u32{ 32 * 1024, 1, 1 }, selectLaunch(.glm_moe_dsa_sel_take, g1m, 2048).grid);
    try testing.expectEqualSlices(c_int, &.{32 * 257 + 8}, selectLaunch(.glm_moe_dsa_sel_part, g1m, 2048).out_shapes[0][0..1]);
    try testing.expectEqual([3]u32{ 1024, 1, 1 }, selectLaunch(.glm_moe_dsa_sel_plan, g1m, 2048).grid);
    const rk = selectLaunch(.glm_moe_dsa_sel_rank, g1m, 2048);
    try testing.expectEqual([3]u32{ 65536, 1, 1 }, rk.grid);
    try testing.expectEqualSlices(c_int, &.{ 1, 2048 }, rk.out_shapes[0][0..rk.out_ranks[0]]);
    try testing.expectEqual([3]u32{ 32 * 513, 1, 1 }, headSumLaunch(32, 2049).grid);
    // `T`, `H`, `K` in the entry's order: the template the combine's text names
    var reg = try initOrPrint(&embedded, manifest_sha256);
    defer reg.deinit();
    var shapes: [max_outputs][]const c_int = undefined;
    var template: [16]kset.TemplateArg = undefined;
    const l = launchOf(&reg, .glm_moe_dsa_combine, &c, &shapes, &template);
    try testing.expectEqualStrings("T", l.template[0].name);
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, l.template[0].value.dtype);
    try testing.expectEqual(@as(i32, 6144), l.template[1].value.int);
    try testing.expectEqual(@as(i32, 8), l.template[2].value.int);
}
