//! GLM-5.3's multi-token prediction head (the release's layer `num_hidden_layers`, `num_nextn_predict_layers` = 1) and
//! the draft lane's state over it. Pair p is (the token at p + 1, the target's final-normed hidden at p); the head
//! computes `h = layer(eh_proj(cat[enorm(embed(token)), hnorm(hidden)]))` and its logits `lm_head(shared_head.norm(h))`
//! with the target's embedding and head (transformers `MtpLayer` / `MtpModel`, modeling_layers.py; vLLM
//! `DeepSeekMultiTokenPredictorLayer`). The layer is the trunk's decoder layer (MLA with a full indexer, a routed MLP
//! with its shared expert) over its own cache: pair p's latent, rope key and indexer key at position p.
//!
//! A round's first step appends every pending pair (the pairs the target verified since the last round) and runs the
//! layer for the last one, which drafts the first token. Depth k > 1 runs the same layer on (the draft k - 1,
//! shared_head.norm(h) of the step before) at position p + k - 1, the last pair's p. `index_share_for_mtp_iteration`
//! (vLLM's `set_skip_topk`): such a step runs no indexer and attends the keys the first step's row selected, every
//! committed pair's key while they fit `index_topk`; it appends nothing, so a rejected draft leaves the cache as it was.
//!
//! The residents are the published BF16 tensors of `mtp/mtp-residents.safetensors`, bound as they are: `kv_b_proj`
//! split into the per-head `embed_q` / `unembed_out` by a reshape and slices (views of the same bytes, the reference's
//! unquantized sanitize). The routed experts are a bank kind bound at comptime: `.exl3` (the served lane: the EXL3
//! mini-expert records of `mtp/mtp-experts.bin`, resident, through sushi's EXL3 MoE on the host's `mlx_host`) or
//! `.dense` (the CPU lane's fixture: BF16 `mlp.switch_mlp.*` tensors in the residents file), or `.affine` (the affine
//! module's: the release's experts quantized to 4-bit affine at group 64 as mlx-lm quantizes a SwitchLinear,
//! `mlp.switch_mlp.*.{weight,scales,biases}` in the residents file, through MLX's gather_qmm;
//! scripts/glm53_mtp_affine.py writes the directory from the release's FP8 shards).

const std = @import("std");
const env = @import("mlx_host").env;
const mlx = @import("sdk").mlx;
const sdk = @import("sdk");
const log = sdk.log;
const glm = @import("glm_moe_dsa.zig");
const graph = @import("graph.zig");
const ops = @import("rt/streamed/ops.zig");
const cache_mod = @import("cache.zig");
const settings = @import("settings.zig");
const acceptance = @import("rt/streamed/sdk_ext.zig").acceptance;
const exl3 = @import("exl3_bank.zig");
const topk_mod = @import("topk.zig");
const router_mod = @import("router.zig");
const trunk_kernels = @import("trunk_kernels.zig");
const bo = @import("rt/streamed/build_flags.zig");
/// The acceptance-by-top-probability histogram (`Counts.decided`, `accepted_by_p`, `ProbLine`) and the per-step
/// reduction it reads: a diagnostic, in profile builds (`build_flags.glm_mtp_histograms`) and the tests only.
pub const histograms: bool = bo.glm_mtp_histograms or @import("builtin").is_test;

const G = graph.G;
const T = G.T;
const Diag = glm.Diag;

pub const dir_name = exl3.mtp_dir;
pub const residents_file = "mtp-residents.safetensors";
pub const bank_file = exl3.mtp_sidecar_file;
/// The deepest draft a round verifies (depth + 1 rows of top-8 routes in one decode-lane call).
pub const max_depth = settings.Config.max_mtp_depth;
/// Prompt pairs whose keys one append covers (the prompt pass's catch-up, in chunks).
pub const append_rows: u32 = 2048;
/// Serial steps whose hidden the lane keeps for a later round; past them the lane stops tracking the request.
pub const max_pending: u32 = 64;

pub const BankKind = enum { exl3, dense, affine };

pub const Refusal = error{ MtpPackMissing, MtpConfig, MtpTensorMissing, MtpTensorDtype, MtpTensorShape, MtpTensorUnexpected, MtpBankSize };

fn refuse(diag: ?*Diag, err: Refusal, comptime fmt: []const u8, args: anytype) Refusal {
    if (diag) |d| d.set(fmt, args);
    return err;
}

/// The MTP layer as a one-layer model of the trunk's config: index 0, a full indexer, a routed MLP. Never deinit'd
/// (it borrows nothing it frees).
pub fn layerConfig(c: *const glm.Config) glm.Config {
    var m = c.*;
    m.n_layers = 1;
    m.indexer_types = @splat(.shared);
    m.indexer_types[0] = .full;
    m.mlp_types = @splat(.dense);
    m.mlp_types[0] = .sparse;
    m.owned_overrides = &.{};
    m.owned_paths = &.{};
    return m;
}

/// The release's config.json beside an MTP layer converted on its own (`mtp/config.json`, scripts/glm53_mtp_affine.py):
/// a conversion that strips the layer (mlx-community's 4-bit sets num_nextn_predict_layers 0) takes the lane's two fields
/// from it, once its trunk dims are the pack's (else refused by name). Without the file, `c` as it is.
pub const release_config_file = "config.json";

pub fn checkConfigAt(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const glm.Config, depth: u32, diag: ?*Diag) !void {
    var e = c.*;
    if (c.n_nextn < 1) {
        const path = try std.fmt.allocPrint(gpa, "{s}/{s}/{s}", .{ dir, dir_name, release_config_file });
        defer gpa.free(path);
        const text = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 20)) catch |err| switch (err) {
            error.FileNotFound => return checkConfig(c, depth, diag),
            error.OutOfMemory => return error.OutOfMemory,
            else => return refuse(diag, error.MtpConfig, "{s}: {s}", .{ path, @errorName(err) }),
        };
        defer gpa.free(text);
        const R = struct { num_hidden_layers: u32 = 0, hidden_size: u32 = 0, n_routed_experts: u32 = 0, moe_intermediate_size: u32 = 0, vocab_size: u32 = 0, num_attention_heads: u32 = 0, kv_lora_rank: u32 = 0, q_lora_rank: u32 = 0, num_nextn_predict_layers: u32 = 0, index_share_for_mtp_iteration: bool = false };
        const p = std.json.parseFromSlice(R, gpa, text, .{ .ignore_unknown_fields = true }) catch return refuse(diag, error.MtpConfig, "{s}: not a config.json this build reads", .{path});
        defer p.deinit();
        const r = p.value;
        if (r.num_hidden_layers != c.n_layers or r.hidden_size != c.hidden_size or r.n_routed_experts != c.n_routed_experts or r.moe_intermediate_size != c.moe_intermediate_size or r.vocab_size != c.vocab_size or r.num_attention_heads != c.n_heads or r.kv_lora_rank != c.kv_lora_rank or r.q_lora_rank != c.q_lora_rank)
            return refuse(diag, error.MtpConfig, "{s}: the release's dims are not the pack's (layers {d}, hidden {d}, experts {d})", .{ path, r.num_hidden_layers, r.hidden_size, r.n_routed_experts });
        e.n_nextn = r.num_nextn_predict_layers;
        e.index_share_mtp = r.index_share_for_mtp_iteration;
        log.info("glm_moe_dsa: MTP layer's config from {s}: num_nextn_predict_layers {d}, index_share_for_mtp_iteration {}\n", .{ path, e.n_nextn, e.index_share_mtp });
    }
    return checkConfig(&e, depth, diag);
}

/// The release's config as the lane needs it: an MTP layer, and a selection shared across a round's steps when the
/// lane drafts more than one token (the lane implements `index_share_for_mtp_iteration` only).
pub fn checkConfig(c: *const glm.Config, depth: u32, diag: ?*Diag) Refusal!void {
    if (c.n_nextn < 1) return refuse(diag, error.MtpConfig, "config: num_nextn_predict_layers is {d} (the draft lane needs the release's MTP layer)", .{c.n_nextn});
    if (depth > 1 and !c.index_share_mtp) return refuse(diag, error.MtpConfig, "config: index_share_for_mtp_iteration is not true (a draft past the first reuses the first step's selection; mtp_depth {d})", .{depth});
}

// ── the pack's MTP directory, host side ──

/// The MTP layer's residents as published (BF16; the indexer, the router and its bias as stored), names in `a`.
/// `.dense` adds the routed experts' `mlp.switch_mlp.{gate,up,down}_proj.weight` `[E, out, in]` (the CPU lane's);
/// `.affine` their 4-bit affine `weight` (U32 `[E, out, in / 8]`), `scales` and `biases` (BF16 `[E, out, in / 64]`).
pub fn residentSpec(a: std.mem.Allocator, c: *const glm.Config, kind: BankKind) ![]glm.Param {
    var out: std.ArrayList(glm.Param) = .empty;
    const bf16 = &[_]glm.StDtype{.BF16};
    const S = struct {
        fn add(o: *std.ArrayList(glm.Param), al: std.mem.Allocator, l: u32, rest: []const u8, dtypes: []const glm.StDtype, shape: []const u64) !void {
            var p: glm.Param = .{ .name = try std.fmt.allocPrint(al, "model.layers.{d}.{s}", .{ l, rest }), .dtypes = dtypes, .rank = @intCast(shape.len) };
            @memcpy(p.shape[0..shape.len], shape);
            try o.append(al, p);
        }
    };
    const l = c.n_layers;
    const h: u64 = c.hidden_size;
    const heads: u64 = c.n_heads;
    const si: u64 = @as(u64, c.moe_intermediate_size) * c.n_shared_experts;
    const e: u64 = c.n_routed_experts;
    for ([_][]const u8{ "enorm.weight", "hnorm.weight", "shared_head.norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight" }) |n| try S.add(&out, a, l, n, bf16, &.{h});
    try S.add(&out, a, l, "eh_proj.weight", bf16, &.{ h, 2 * h });
    try S.add(&out, a, l, "self_attn.q_a_proj.weight", bf16, &.{ c.q_lora_rank, h });
    try S.add(&out, a, l, "self_attn.q_a_layernorm.weight", bf16, &.{c.q_lora_rank});
    try S.add(&out, a, l, "self_attn.q_b_proj.weight", bf16, &.{ heads * c.qHeadDim(), c.q_lora_rank });
    try S.add(&out, a, l, "self_attn.kv_a_proj_with_mqa.weight", bf16, &.{ c.kv_lora_rank + c.qk_rope_head_dim, h });
    try S.add(&out, a, l, "self_attn.kv_a_layernorm.weight", bf16, &.{c.kv_lora_rank});
    try S.add(&out, a, l, "self_attn.kv_b_proj.weight", bf16, &.{ heads * (c.qk_nope_head_dim + c.v_head_dim), c.kv_lora_rank });
    try S.add(&out, a, l, "self_attn.o_proj.weight", bf16, &.{ h, heads * c.v_head_dim });
    try S.add(&out, a, l, "self_attn.indexer.wq_b.weight", &glm.float_dtypes, &.{ @as(u64, c.index_n_heads) * c.index_head_dim, c.q_lora_rank });
    try S.add(&out, a, l, "self_attn.indexer.wk.weight", &glm.float_dtypes, &.{ c.index_head_dim, h });
    try S.add(&out, a, l, "self_attn.indexer.k_norm.weight", &glm.float_dtypes, &.{c.index_head_dim});
    try S.add(&out, a, l, "self_attn.indexer.k_norm.bias", &glm.float_dtypes, &.{c.index_head_dim});
    try S.add(&out, a, l, "self_attn.indexer.weights_proj.weight", &glm.float_dtypes, &.{ c.index_n_heads, h });
    try S.add(&out, a, l, "mlp.gate.weight", &glm.float_dtypes, &.{ e, h });
    try S.add(&out, a, l, "mlp.gate.e_score_correction_bias", &glm.float_dtypes, &.{e});
    try S.add(&out, a, l, "mlp.shared_experts.gate_proj.weight", bf16, &.{ si, h });
    try S.add(&out, a, l, "mlp.shared_experts.up_proj.weight", bf16, &.{ si, h });
    try S.add(&out, a, l, "mlp.shared_experts.down_proj.weight", bf16, &.{ h, si });
    if (kind == .affine) {
        const inter: u64 = c.moe_intermediate_size;
        const u32s = &[_]glm.StDtype{.U32};
        const g: u64 = glm.group_size;
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }) |proj| {
            const down = std.mem.eql(u8, proj, "down_proj");
            const od: u64 = if (down) h else inter;
            const in: u64 = if (down) inter else h;
            var nb: [64]u8 = undefined;
            try S.add(&out, a, l, try std.fmt.bufPrint(&nb, "mlp.switch_mlp.{s}.weight", .{proj}), u32s, &.{ e, od, in / 8 });
            try S.add(&out, a, l, try std.fmt.bufPrint(&nb, "mlp.switch_mlp.{s}.scales", .{proj}), bf16, &.{ e, od, in / g });
            try S.add(&out, a, l, try std.fmt.bufPrint(&nb, "mlp.switch_mlp.{s}.biases", .{proj}), bf16, &.{ e, od, in / g });
        }
    }
    if (kind == .dense) {
        const inter: u64 = c.moe_intermediate_size;
        try S.add(&out, a, l, "mlp.switch_mlp.gate_proj.weight", bf16, &.{ e, inter, h });
        try S.add(&out, a, l, "mlp.switch_mlp.up_proj.weight", bf16, &.{ e, inter, h });
        try S.add(&out, a, l, "mlp.switch_mlp.down_proj.weight", bf16, &.{ e, h, inter });
    }
    return out.toOwnedSlice(a);
}

/// The residents file against the spec from its header alone: every spec tensor present in one of its dtypes at its
/// exact shape, nothing else. Returns its tensor bytes.
pub fn checkResidents(spec: []const glm.Param, ck: *const glm.Checkpoint, diag: ?*Diag) Refusal!u64 {
    for (spec) |p| {
        const t = ck.tensors.get(p.name) orelse return refuse(diag, error.MtpTensorMissing, "{s}/{s}: {s} missing", .{ dir_name, residents_file, p.name });
        if (std.mem.indexOfScalar(glm.StDtype, p.dtypes, t.dtype) == null) return refuse(diag, error.MtpTensorDtype, "{s}: dtype {t}, want {any}", .{ p.name, t.dtype, p.dtypes });
        if (t.rank != p.rank or !std.mem.eql(u64, t.shape[0..t.rank], p.shapeOf())) return refuse(diag, error.MtpTensorShape, "{s}: shape {any}, want {any}", .{ p.name, t.shape[0..t.rank], p.shapeOf() });
    }
    var bytes: u64 = 0;
    for (ck.tensors.keys(), ck.tensors.values()) |name, t| {
        for (spec) |p| {
            if (std.mem.eql(u8, p.name, name)) break;
        } else return refuse(diag, error.MtpTensorUnexpected, "{s}/{s}: {s} is not a tensor of the MTP layer this build binds", .{ dir_name, residents_file, name });
        bytes += t.end - t.begin;
    }
    return bytes;
}

/// What the lane holds besides its KV, from the pack's headers and manifest (the bill's terms), as MLX allocates it: the
/// residents (each tensor its buffer), and the experts' arrays (each bank layer's segment over its minis) with their slot
/// table (`Exl3.base`, an i32 per expert). The lane measures them at its open (`Lane.measured`).
pub const Facts = struct { resident_bytes: u64, expert_bytes: u64 };

/// The MTP directory of the pack at `dir` checked from its headers (the residents against the spec, the EXL3
/// manifest under the trunk bank's rules, `exl3.Bank.openMtp`): refused by name when it is missing.
pub fn facts(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const glm.Config, kind: BankKind, diag: ?*Diag) !Facts {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const path = try std.fmt.allocPrintSentinel(a, "{s}/{s}/{s}", .{ dir, dir_name, residents_file }, 0);
    if (std.c.access(path.ptr, std.c.F_OK) != 0) return refuse(diag, error.MtpPackMissing, "{s}: no MTP layer in this pack (mtp_depth > 0 needs {s}/ beside the shards: scripts/glm53_pack.py mtp)", .{ path, dir_name });
    var ck = glm.Checkpoint.openFile(gpa, path, diag) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return refuse(diag, error.MtpPackMissing, "{s}: {s}", .{ path, @errorName(e) }),
    };
    defer ck.deinit();
    _ = try checkResidents(try residentSpec(a, c, kind), &ck, diag);
    const page = std.heap.pageSize();
    const resident_bytes = glm.bufferBytes(&ck, page);
    const expert_bytes = switch (kind) {
        .dense, .affine => 0,
        .exl3 => blk: {
            var b = try exl3.Bank.openMtp(a, io, try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, dir_name }), c, diag);
            defer b.deinit();
            var n: u64 = 0;
            for (b.layers) |l| for (l.segments) |sg| {
                n += cache_mod.bufferBytes(@as(u64, l.minis) * l.n_held * sg.length, page);
            };
            break :blk n + cache_mod.bufferBytes(@as(u64, c.n_routed_experts) * @sizeOf(i32), page);
        },
    };
    return .{ .resident_bytes = resident_bytes, .expert_bytes = expert_bytes };
}

const host_caps = @import("rt/streamed/host_caps.zig");
const sushi = if (host_caps.exl3) @import("mlx_host").exl3.sushi else @compileError("glm_moe_dsa: this host exports no exl3 (host_caps): the reference must sit behind host_caps.glm");

// ── the routed experts ──

/// The MTP layer's routed experts of bank kind `kind`: `moe(x [n, hidden], indices [n, k] int32, scores [n, k] f32)`
/// = the weighted sum `[n, hidden]` in x's dtype.
pub fn Experts(comptime kind: BankKind) type {
    return switch (kind) {
        .dense => Dense,
        .exl3 => Exl3,
        .affine => Affine,
    };
}

/// BF16 experts `[E, out, in]` (the fixture's), each routed expert's matrices taken by id and multiplied in a batch.
pub const Dense = struct {
    gate: T,
    up: T,
    down: T,

    pub fn open(_: std.mem.Allocator, _: std.Io, _: []const u8, c: *const glm.Config, w: *const sdk.Weights, diag: ?*Diag) !Dense {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp", .{c.n_layers});
        return .{ .gate = try get(w, p, "gate_proj.weight", diag), .up = try get(w, p, "up_proj.weight", diag), .down = try get(w, p, "down_proj.weight", diag) };
    }

    pub fn deinit(_: *Dense) void {}

    pub fn moe(self: *const Dense, g: *G, x: T, indices: T, scores: T) !T {
        const k: c_int = g.shapeOf(indices).dim(1);
        const n: c_int = g.shapeOf(x).dim(0);
        const h: c_int = g.shapeOf(x).dim(1);
        const flat = try g.reshape(indices, &.{-1});
        const x4 = try g.reshape(x, &.{ n, 1, 1, h });
        const P = struct {
            fn proj(gg: *G, w: T, idx: T, v: T, kk: c_int) !T {
                const ws = try gg.take(w, idx, 0);
                const s = gg.shapeOf(ws);
                return gg.matmul(v, try graph.swapLast(gg, try gg.reshape(ws, &.{ -1, kk, s.dim(1), s.dim(2) })));
            }
        };
        const act = try g.mul(try g.silu(try P.proj(g, self.gate, flat, x4, k)), try P.proj(g, self.up, flat, x4, k));
        const y = try g.reshape(try P.proj(g, self.down, flat, act, k), &.{ n, k, h });
        return g.astype(try g.sum(try g.mul(y, try g.expandDims(scores, -1)), -2, false), g.dtypeOf(y));
    }
};

/// The release's experts at 4-bit affine, group 64 (`mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`
/// `[E, out, in / 8]` and `[E, out, in / 64]`), each routed row through MLX's gather_qmm as mlx-lm's SwitchGLU runs
/// them: `silu(gate) * up`, down, the rows weighted by their scores and summed in f32, back in x's dtype.
pub const Affine = struct {
    /// gate, up, down; each its weight, scales, biases.
    p: [3][3]T,
    /// Optional trunk kernel set for routed-only fused 4-bit MTP experts (`glm_moe_dsa_mtp_up` / `_down`).
    fused_bound: ?*const trunk_kernels.Bound = null,

    pub fn open(_: std.mem.Allocator, _: std.Io, _: []const u8, c: *const glm.Config, w: *const sdk.Weights, diag: ?*Diag) !Affine {
        var pb: [64]u8 = undefined;
        const pre = try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.switch_mlp", .{c.n_layers});
        var self: Affine = .{ .p = undefined, .fused_bound = null };
        for ([_][]const u8{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, i| for ([_][]const u8{ "weight", "scales", "biases" }, 0..) |part, j| {
            var nb: [64]u8 = undefined;
            self.p[i][j] = try get(w, pre, try std.fmt.bufPrint(&nb, "{s}.{s}", .{ proj, part }), diag);
        };
        return self;
    }

    pub fn deinit(_: *Affine) void {}

    pub fn moe(self: *const Affine, g: *G, x: T, indices: T, scores: T) !T {
        const k: c_int = g.shapeOf(indices).dim(1);
        const n: c_int = g.shapeOf(x).dim(0);
        const h: c_int = g.shapeOf(x).dim(1);
        if (self.fused_bound) |bd| if (n == 1 and g.dtypeOf(x) == .bfloat16) {
            const inter: u32 = @intCast(g.shapeOf(self.p[0][0]).dim(1));
            const ku: u32 = @intCast(k);
            const hu: u32 = @intCast(h);
            if (trunk_kernels.registersFused(ku, hu, inter)) {
                var outs: [1]mlx.mlx_array = undefined;
                const up_in = [_]mlx.mlx_array{ x, indices, self.p[0][0], self.p[0][1], self.p[0][2], self.p[1][0], self.p[1][1], self.p[1][2] };
                const up_cfg = trunk_kernels.mtpUpLaunch(ku, hu, inter, .bfloat16);
                try bd.apply(.glm_moe_dsa_mtp_up, &up_in, &up_cfg, &outs);
                const act_h = try g.adopt(outs[0]);
                const dn_in = [_]mlx.mlx_array{ act_h, indices, scores, self.p[2][0], self.p[2][1], self.p[2][2] };
                const dn_cfg = trunk_kernels.mtpDownLaunch(ku, hu, inter, .bfloat16);
                try bd.apply(.glm_moe_dsa_mtp_down, &dn_in, &dn_cfg, &outs);
                return g.adopt(outs[0]);
            }
        };
        const rhs = try g.astype(try g.reshape(indices, &.{-1}), .uint32);
        const xr = try g.reshape(try g.broadcastTo(try g.reshape(x, &.{ n, 1, h }), &.{ n, k, h }), &.{ n * k, 1, h });
        const P = struct {
            fn proj(gg: *G, v: T, q: [3]T, idx: T) !T {
                return gg.gatherMatmul(v, q[0], q[1], q[2], idx, 4, glm.group_size, .affine, false);
            }
        };
        const act = try g.mul(try g.silu(try P.proj(g, xr, self.p[0], rhs)), try P.proj(g, xr, self.p[1], rhs));
        const y = try g.reshape(try P.proj(g, act, self.p[2], rhs), &.{ n, k, h });
        return g.astype(try g.sum(try g.mul(y, try g.expandDims(scores, -1)), -2, false), g.dtypeOf(y));
    }
};

/// The EXL3 bank: each bank layer (one K) its nine components as resident arrays `[minis, ...]` (the records'
/// segments, bytes unchanged; the trellis read as uint16), and per expert its first mini's slot across the bank
/// layers. A routed expert is its `tp` minis at the expert's score (`scripts/glm53_pack.py`).
pub const Exl3 = struct {
    banks: [2]sushi.Bank = undefined,
    n_banks: usize = 0,
    /// int32 [E]: the expert's first mini slot (its bank layer's offset + local x tp).
    base: T,
    tp: c_int,
    /// Every array this bank made.
    owned: std.ArrayList(T) = .empty,
    gpa: std.mem.Allocator,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const glm.Config, _: *const sdk.Weights, diag: ?*Diag) !Exl3 {
        const mdir = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, dir_name });
        defer gpa.free(mdir);
        // Its sidecar past the page cache (the experts are resident in MLX arrays; a cached copy would only take the
        // box's memory).
        var m = try exl3.Bank.openMtp(gpa, io, mdir, c, diag);
        defer m.deinit();
        var self: Exl3 = .{ .base = undefined, .tp = @intCast(m.tp), .gpa = gpa };
        errdefer self.deinit();
        var slot_base: [2]u32 = .{ 0, 0 };
        var next: u32 = 0;
        for (m.layers, 0..) |l, b| {
            // An empty bank layer holds no expert: no arrays, no group of the MoE.
            if (m.slots[b].empty()) continue;
            const n_minis = l.minis * l.n_held;
            slot_base[b] = next;
            next += n_minis;
            var arrs: [9]T = undefined;
            for (l.segments, 0..) |sg, ci| {
                // On mapped pages, unmapped at the copy's end: a large block freed to libc's malloc can stay in the
                // process's footprint (its large cache), outside every term of the bill.
                const host = try std.heap.page_allocator.alloc(u8, @intCast(@as(u64, n_minis) * sg.length));
                defer std.heap.page_allocator.free(host);
                for (0..n_minis) |mi| {
                    const off = l.base_offset + mi * l.record_bytes + sg.offset;
                    sdk.io_util.readAligned(m.sidecar.fd, host[mi * sg.length ..][0..@intCast(sg.length)], off) catch return refuse(diag, error.MtpBankSize, "{s}: short read at {d}", .{ m.sidecar_path, off });
                }
                var shape: [4]c_int = undefined;
                shape[0] = @intCast(n_minis);
                for (sg.shape[0..sg.rank], 0..) |x, i| shape[i + 1] = @intCast(x);
                const arr = mlx.mlx_array_new_data(host.ptr, &shape, @intCast(1 + sg.rank), exl3.mlxDtype(sg.dtype));
                if (arr.ctx == null) return error.MlxError;
                try self.owned.append(gpa, arr);
                arrs[ci] = arr;
            }
            // code = trellis, rout = svh (the output side), rin = suh (the input side).
            self.banks[self.n_banks] = .{
                .gate = .{ .trellis = arrs[0], .svh = arrs[1], .suh = arrs[2] },
                .up = .{ .trellis = arrs[3], .svh = arrs[4], .suh = arrs[5] },
                .down = .{ .trellis = arrs[6], .svh = arrs[7], .suh = arrs[8] },
            };
            self.n_banks += 1;
        }
        const base = try gpa.alloc(i32, m.n_experts);
        defer gpa.free(base);
        for (base, 0..) |*x, e| {
            const b = m.streamLayer(0, @intCast(e));
            x.* = @intCast(slot_base[b] + m.local[b * m.n_experts + e] * m.tp);
        }
        const shape = [_]c_int{@intCast(base.len)};
        self.base = mlx.mlx_array_new_data(base.ptr, &shape, 1, .int32);
        if (self.base.ctx == null) return error.MlxError;
        try self.owned.append(gpa, self.base);
        var n: u64 = 0;
        for (m.layers) |l| n += @as(u64, l.minis) * l.n_held * l.logical_bytes;
        log.info("glm_moe_dsa: MTP experts {d} bank layers, {d} minis, {d} B resident ({s})\n", .{ m.layers.len, next, n, m.sidecar_path });
        return self;
    }

    pub fn deinit(self: *Exl3) void {
        for (self.owned.items) |x| _ = mlx.mlx_array_free(x);
        self.owned.deinit(self.gpa);
        self.n_banks = 0;
    }

    /// The minis' slots and scores of the routed experts `[1, n, k * tp]`, then sushi's EXL3 MoE over the bank layers.
    pub fn moe(self: *const Exl3, g: *G, x: T, indices: T, scores: T) !T {
        const sh = g.shapeOf(indices);
        const n = sh.dim(0);
        const k = sh.dim(1);
        const h = g.shapeOf(x).dim(1);
        const first = try g.reshape(try g.take(self.base, try g.reshape(indices, &.{-1}), 0), &.{ n, k, 1 });
        const ranks = try g.reshape(try g.arange(0, @floatFromInt(self.tp), 1, .int32), &.{ 1, 1, self.tp });
        const slots = try g.reshape(try g.add(first, ranks), &.{ 1, n, k * self.tp });
        const sc = try g.reshape(try g.broadcastTo(try g.reshape(scores, &.{ n, k, 1 }), &.{ n, k, self.tp }), &.{ 1, n, k * self.tp });
        const y = try g.adopt(try sushi.moeGroups(g.s, try g.reshape(x, &.{ 1, n, h }), self.banks[0..self.n_banks], slots, sc, .mcg, false));
        return g.reshape(y, &.{ n, h });
    }
};

fn get(w: *const sdk.Weights, prefix: []const u8, rest: []const u8, diag: ?*Diag) !T {
    var buf: [192]u8 = undefined;
    return w.need(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, rest }), diag, error.MtpTensorMissing, "not in the MTP residents");
}

// ── the head ──

/// The MTP layer's residents bound (dense BF16 by default, or quantized in-memory to 4-bit affine group 64 when
/// `quant4` is set, dropping the BF16 tensors to save ~410 MB wired RAM and 32% draft bandwidth).
pub const Head = struct {
    layer: graph.Layer,
    eh_proj: graph.QLinear,
    enorm: T,
    hnorm: T,
    head_norm: T,
    /// Kept views or quantized arrays owned by the head, released in `deinit`.
    owned: [40]T = undefined,
    n_owned: usize = 0,

    fn keepOwned(owned: *[40]T, n: *usize, g: *G, x: T) T {
        const k = g.keep(x);
        owned[n.*] = k;
        n.* += 1;
        return k;
    }

    fn bindProj(g: *G, w: *sdk.Weights, owned: *[40]T, n: *usize, pre: []const u8, rest: []const u8, quant4: bool, diag: ?*Diag) !graph.QLinear {
        var buf: [192]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ pre, rest });
        const src = try w.need(name, diag, error.MtpTensorMissing, "not in the MTP residents");
        if (!quant4) return graph.QLinear.dense(src);
        const m = g.mark();
        defer g.resetTo(m);
        const parts = try ops.quantizeAffine(g, src, glm.group_size, 4);
        try g.evalAll(&parts);
        const kw = keepOwned(owned, n, g, parts[0]);
        const ks = keepOwned(owned, n, g, parts[1]);
        const kb = keepOwned(owned, n, g, parts[2]);
        w.drop(name);
        return .{ .w = kw, .s = ks, .b = kb, .bits = 4 };
    }

    pub fn bind(g: *G, w: *sdk.Weights, c: *const glm.Config, quant4: bool, diag: ?*Diag) !Head {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}", .{c.n_layers});
        const d = graph.QLinear.dense;
        const m0 = g.mark();
        defer g.resetTo(m0);
        var owned: [40]T = undefined;
        var n_owned: usize = 0;
        errdefer for (owned[0..n_owned]) |v| g.release(v);
        // kv_b_proj [heads * (nope + v), kv_lora] -> [heads, nope + v, kv_lora]; embed_q's weight is the nope rows
        // swapped (mlx-lm's `MultiLinear` [heads, kv_lora, nope]), unembed_out's the v rows [heads, v, kv_lora].
        const heads: c_int = @intCast(c.n_heads);
        const nope: c_int = @intCast(c.qk_nope_head_dim);
        const vd: c_int = @intCast(c.v_head_dim);
        const kvr: c_int = @intCast(c.kv_lora_rank);
        const v3 = try g.reshape(try get(w, p, "self_attn.kv_b_proj.weight", diag), &.{ heads, nope + vd, kvr });
        const eq_v = try graph.swapLast(g, try g.slice(v3, &.{ 0, 0, 0 }, &.{ heads, nope, kvr }, &.{ 1, 1, 1 }));
        const uo_v = try g.slice(v3, &.{ 0, nope, 0 }, &.{ heads, nope + vd, kvr }, &.{ 1, 1, 1 });
        const eq_q: graph.QLinear = if (quant4) blk: {
            const parts = try ops.quantizeAffine(g, eq_v, glm.group_size, 4);
            try g.evalAll(&parts);
            break :blk .{ .w = keepOwned(&owned, &n_owned, g, parts[0]), .s = keepOwned(&owned, &n_owned, g, parts[1]), .b = keepOwned(&owned, &n_owned, g, parts[2]), .bits = 4 };
        } else d(keepOwned(&owned, &n_owned, g, eq_v));
        const uo_q: graph.QLinear = if (quant4) blk: {
            const parts = try ops.quantizeAffine(g, uo_v, glm.group_size, 4);
            try g.evalAll(&parts);
            break :blk .{ .w = keepOwned(&owned, &n_owned, g, parts[0]), .s = keepOwned(&owned, &n_owned, g, parts[1]), .b = keepOwned(&owned, &n_owned, g, parts[2]), .bits = 4 };
        } else d(keepOwned(&owned, &n_owned, g, uo_v));
        if (quant4) {
            var kbuf: [192]u8 = undefined;
            w.drop(try std.fmt.bufPrint(&kbuf, "{s}.self_attn.kv_b_proj.weight", .{p}));
        }
        const at = struct {
            fn f(ww: *const sdk.Weights, pre: []const u8, rest: []const u8, dg: ?*Diag) !T {
                return get(ww, pre, rest, dg);
            }
        }.f;
        return .{
            .layer = .{
                .input_norm = try at(w, p, "input_layernorm.weight", diag),
                .post_norm = try at(w, p, "post_attention_layernorm.weight", diag),
                .q_a = try bindProj(g, w, &owned, &n_owned, p, "self_attn.q_a_proj.weight", quant4, diag),
                .q_a_norm = try at(w, p, "self_attn.q_a_layernorm.weight", diag),
                .q_b = try bindProj(g, w, &owned, &n_owned, p, "self_attn.q_b_proj.weight", quant4, diag),
                .kv_a = try bindProj(g, w, &owned, &n_owned, p, "self_attn.kv_a_proj_with_mqa.weight", quant4, diag),
                .kv_a_norm = try at(w, p, "self_attn.kv_a_layernorm.weight", diag),
                .embed_q = eq_q,
                .unembed_out = uo_q,
                .o = try bindProj(g, w, &owned, &n_owned, p, "self_attn.o_proj.weight", quant4, diag),
                .indexer = .{
                    .wq_b = try bindProj(g, w, &owned, &n_owned, p, "self_attn.indexer.wq_b.weight", quant4, diag),
                    .wk = try bindProj(g, w, &owned, &n_owned, p, "self_attn.indexer.wk.weight", quant4, diag),
                    .k_norm_w = try at(w, p, "self_attn.indexer.k_norm.weight", diag),
                    .k_norm_b = try at(w, p, "self_attn.indexer.k_norm.bias", diag),
                    .weights_proj = d(try at(w, p, "self_attn.indexer.weights_proj.weight", diag)),
                },
                .router = .{ .w = try at(w, p, "mlp.gate.weight", diag), .bias = try at(w, p, "mlp.gate.e_score_correction_bias", diag) },
                .shared = .{
                    .gate = try bindProj(g, w, &owned, &n_owned, p, "mlp.shared_experts.gate_proj.weight", quant4, diag),
                    .up = try bindProj(g, w, &owned, &n_owned, p, "mlp.shared_experts.up_proj.weight", quant4, diag),
                    .down = try bindProj(g, w, &owned, &n_owned, p, "mlp.shared_experts.down_proj.weight", quant4, diag),
                },
            },
            .eh_proj = try bindProj(g, w, &owned, &n_owned, p, "eh_proj.weight", quant4, diag),
            .enorm = try at(w, p, "enorm.weight", diag),
            .hnorm = try at(w, p, "hnorm.weight", diag),
            .head_norm = try at(w, p, "shared_head.norm.weight", diag),
            .owned = owned,
            .n_owned = n_owned,
        };
    }

    pub fn deinit(self: *Head, g: *G) void {
        for (self.owned[0..self.n_owned]) |v| g.release(v);
    }
};

// ── acceptance ──

/// A round's decision on the verify rows' logits `[w, vocab]` (row i scores the token after row i's): how many
/// drafts the target accepts and the token after them (the correction, or the bonus when all are accepted).
pub const Decision = struct { accepted: u32, next: u32 };

/// `drafts` against `logits` under `mode` and the request's sampling (`base`: the absolute position of row 0, the
/// sampled draws' key). Greedy: exact accepts a draft equal to its row's argmax; typical accepts one whose probability
/// at temperature 1 exceeds min(eps, delta * exp(-entropy)) (the host's `sdk.acceptance.typicalThreshold`); the
/// correction and the bonus are the argmax. Sampled: every draft lane's rules (`sdk_ext.acceptance`): exact is the
/// sample-then-verify rule (`sampledRows`: every row's token the tempered, filtered row's position-keyed draw, a draft
/// accepted when it is that token: the serial step's tokens); typical (`typicalRows`) tests the same p against its own entropy and draws
/// the correction and the bonus from p.
/// `prepare`, one eval of its arrays, `DecisionArrays.read`.
pub fn decide(g: *G, logits: T, drafts: []const u32, mode: sdk.acceptance.Mode, sampling: sdk.SamplingParams, base: u64) !Decision {
    const p = try prepare(g, logits, drafts, mode, sampling, base);
    try g.evalAll(&.{ p.tok, p.flags orelse p.tok });
    return p.read(g);
}

/// Maximum draft tokens verified in one round across all native draft lanes (MTP up to 5, DFlash2 up to 7).
pub const max_verify_drafts: u32 = 7;

/// A decision's device arrays on the verify rows' logits (`prepare`): each row's token (`tok`, uint32 [w]: the
/// argmax or the draw) and the drafted rows' acceptance flags (`flags`, bool [drafts]; null: greedy exact, whose drafts
/// the host compares with `tok`).
pub const DecisionArrays = struct {
    tok: T,
    flags: ?T = null,
    w: usize,
    drafts: [max_verify_drafts]u32 = undefined,
    n_drafts: usize,

    /// The decision from the arrays the caller's eval produced, read in place: no wait on the GPU (`G.readU32`;
    /// `error.NotEvaluated` when that eval did not include `tok` and `flags`).
    pub fn read(p: *const DecisionArrays, g: *G) !Decision {
        var tok: [max_verify_drafts + 1]u32 = undefined;
        var flags: [max_verify_drafts]bool = undefined;
        _ = try g.readU32(p.tok, tok[0..p.w]);
        if (p.flags) |f| _ = try g.readBool(f, flags[0..p.n_drafts]);
        var a: u32 = 0;
        while (a < p.n_drafts) : (a += 1) {
            const ok = if (p.flags != null) flags[a] else p.drafts[a] == tok[a];
            if (!ok) break;
        }
        return .{ .accepted = a, .next = tok[a] };
    }
};

/// `decide`'s graph, not evaluated: the caller evaluates `tok` and `flags` (a round: with the verify's own outputs).
pub fn prepare(g: *G, logits: T, drafts: []const u32, mode: sdk.acceptance.Mode, sampling: sdk.SamplingParams, base: u64) !DecisionArrays {
    const w: usize = @intCast(g.shapeOf(logits).dim(0));
    std.debug.assert(w == drafts.len + 1 and w <= max_verify_drafts + 1);
    const typ: ?acceptance.Typical = switch (mode) {
        .typical => |t| t,
        .exact => null,
        else => return error.MtpAcceptanceNotImplemented,
    };
    var p: DecisionArrays = .{ .tok = undefined, .w = w, .n_drafts = drafts.len };
    @memcpy(p.drafts[0..drafts.len], drafts);
    if (sampling.greedy()) {
        p.tok = try g.argmax(logits, -1);
        if (typ) |t| if (drafts.len > 0) {
            p.flags = try acceptance.typicalFlags(g, logits, drafts, t);
        };
    } else {
        const sm = acceptance.Params.of(sampling);
        const sr = if (typ) |t| try acceptance.typicalRows(g, logits, sm, base, drafts, t) else try acceptance.sampledRows(g, logits, sm, base, drafts);
        p.tok = sr.tok;
        p.flags = sr.accept;
    }
    return p;
}

// ── the lane ──

/// The lane's counters over one request (the host's `sdk.DraftStats` and the request's line).
pub const Counts = struct {
    rounds: u64 = 0,
    drafted: u64 = 0,
    accepted: u64 = 0,
    generated: u64 = 0,
    /// Rounds the lane ran without drafts (the budget's last tokens, or a request it did not track).
    serial: u64 = 0,
    wall_ns: u64 = 0,
    /// The rounds' time in the drafts (the MTP steps) and in the verify: its forward, its one eval (which computes the
    /// decision's arrays too, `prepare`) and the stream's flush. The decision's read and the commit are the rest of
    /// `wall_ns`.
    draft_ns: u64 = 0,
    verify_ns: u64 = 0,
    /// The largest rise of MLX's high-water mark over a round's start (the round's transient, measured).
    peak_rise: u64 = 0,
    /// The verify's demand reads in bytes, and of them the reads whose expert no kept row routes (the first row of
    /// the layer's call that routes it is past the accepted ones): the rejected rows' own reads.
    verify_bytes: u64 = 0,
    rejected_bytes: u64 = 0,
    /// Per tenth of the head's top probability at a draft step: the steps the decision reached (the accepted ones
    /// and the first rejected one) and the accepted ones.
    decided: [10]u64 = @splat(0),
    accepted_by_p: [10]u64 = @splat(0),
};

/// The tenth of `p` (a probability): 0 .. 9.
pub fn tenth(p: f32) usize {
    return @min(@as(usize, @intFromFloat(@max(p, 0) * 10)), 9);
}

/// The lane's line at the request's end.
pub const Line = struct {
    depth: u32,
    mode: []const u8,
    delta: f32,
    c: Counts,

    pub fn format(p: Line, w: *std.Io.Writer) std.Io.Writer.Error!void {
        const rounds: f64 = @floatFromInt(@max(p.c.rounds, 1));
        const rate: f64 = if (p.c.drafted == 0) 0 else 100 * @as(f64, @floatFromInt(p.c.accepted)) / @as(f64, @floatFromInt(p.c.drafted));
        const s = @as(f64, @floatFromInt(p.c.wall_ns)) / 1e9;
        try w.print("glm_moe_dsa: mtp depth {d} acceptance {s}", .{ p.depth, p.mode });
        if (std.mem.eql(u8, p.mode, "typical")) try w.print(" (delta {d})", .{p.delta});
        try w.print(": {d} rounds ({d} without drafts), {d} drafted, {d} accepted ({d:.1}%), {d:.2} accepted / {d:.2} tokens per round, {d} tokens in {d:.2} s ({d:.1} tok/s; drafts {d:.2} s, verify {d:.2} s; round peak {d:.0} MB)", .{
            p.c.rounds,                                           p.c.serial,                                            p.c.drafted, p.c.accepted, rate,
            @as(f64, @floatFromInt(p.c.accepted)) / rounds,       @as(f64, @floatFromInt(p.c.generated)) / rounds,       p.c.generated, s,
            if (s == 0) 0 else @as(f64, @floatFromInt(p.c.generated)) / s, @as(f64, @floatFromInt(p.c.draft_ns)) / 1e9, @as(f64, @floatFromInt(p.c.verify_ns)) / 1e9,
            @as(f64, @floatFromInt(p.c.peak_rise)) / 1e6,
        });
        const gb = @as(f64, @floatFromInt(p.c.verify_bytes)) / 1e9;
        try w.print(", verify reads {d:.2} GB ({d:.3} GB per emitted token), {d:.2} GB of it for rejected rows only", .{
            gb, if (p.c.generated == 0) 0 else gb / @as(f64, @floatFromInt(p.c.generated)), @as(f64, @floatFromInt(p.c.rejected_bytes)) / 1e9,
        });
    }
};

/// The lane's acceptance by the head's top probability, at the request's end.
pub const ProbLine = struct {
    c: Counts,

    pub fn format(p: ProbLine, w: *std.Io.Writer) std.Io.Writer.Error!void {
        try w.writeAll("glm_moe_dsa: mtp acceptance by the head's top probability (accepted / decided):");
        for (p.c.decided, p.c.accepted_by_p, 0..) |d, acc, i| try w.print("{s} {d}.{d} {d}/{d}", .{ if (i == 0) "" else ",", i / 10, i % 10, acc, d });
    }
};

/// The MTP head over its cache, with bank kind `kind`. The cache holds the pairs 0 .. `cache.len - 1`; `pending` the
/// target's final-normed hidden of the positions `cache.len ..` whose pairs are not appended yet (their next tokens
/// arrive later): `cache.len + n_pending` is the target's length while the lane tracks the request.
pub fn Lane(comptime kind: BankKind) type {
    return struct {
        const Self = @This();
        pub const Bank = Experts(kind);

        gpa: std.mem.Allocator,
        /// The MTP layer as a one-layer config (its cache's and its attention's).
        cfg1: glm.Config,
        weights: sdk.Weights,
        head: Head,
        bank: Bank,
        cache: graph.Cache,
        pending: ?T = null,
        n_pending: u32 = 0,
        depth: u32,
        mode: sdk.acceptance.Mode,
        counts: Counts = .{},
        /// The head's top probability at each step of the last round's drafts.
        top_p: [max_depth]f32 = @splat(0),
        /// Logged once per request that the lane stopped tracking.
        untracked_logged: bool = false,
        /// The indexer's top-k route the module built at its construction (`graph.Routes.topk`; null: argpartition).
        topk: ?*const topk_mod.Kernels = null,
        /// Optional fused router kernels for the MTP draft layer.
        router: ?*const router_mod.Kernels = null,
        /// Optional zero-copy scalar FP32 sparse MLA kernels for the MTP draft layer.
        fused_attn: ?*const trunk_kernels.Bound = null,
        /// Optional bit-exact zero-copy Metal 4 NAX sparse MLA kernels for the MTP draft layer.
        exact_attn_nax: ?*const trunk_kernels.Bound = null,
        /// Confidence-gated adaptive MTP depth thresholds (null: fixed `depth`).
        adaptive_p: ?f32 = null,
        adaptive_cum_p: ?f32 = null,
        /// MLX's active bytes the open added (its residents, its experts' arrays and their slot table), measured once:
        /// the module holds them to the bill's term (`glm_moe_dsa_bill.Mtp`).
        measured_bytes: u64 = 0,

        /// The lane over the pack at `dir` (its `mtp/`), `depth` drafts a round, `cap` positions in its cache.
        pub fn open(gpa: std.mem.Allocator, io: std.Io, g: *G, dir: []const u8, c: *const glm.Config, depth: u32, mode: sdk.acceptance.Mode, cap: u32, nocache: bool, diag: ?*Diag) !*Self {
            return openWith(gpa, io, g, dir, c, depth, mode, cap, nocache, false, diag);
        }

        pub fn openWith(gpa: std.mem.Allocator, io: std.Io, g: *G, dir: []const u8, c: *const glm.Config, depth: u32, mode: sdk.acceptance.Mode, cap: u32, nocache: bool, quant4: bool, diag: ?*Diag) !*Self {
            try checkConfigAt(gpa, io, dir, c, depth, diag);
            _ = try facts(gpa, io, dir, c, kind, diag);
            const path = try std.fmt.allocPrintSentinel(gpa, "{s}/{s}/{s}", .{ dir, dir_name, residents_file }, 0);
            defer gpa.free(path);
            var w = sdk.Weights.init(gpa);
            errdefer w.deinit();
            const cpu = mlx.mlx_default_cpu_stream_new();
            defer _ = mlx.mlx_stream_free(cpu);
            try sdk.loader.file(gpa, &w, path.ptr, cpu, .{ .nocache = nocache });
            const self = try gpa.create(Self);
            errdefer gpa.destroy(self);
            self.* = .{ .gpa = gpa, .cfg1 = layerConfig(c), .weights = w, .head = undefined, .bank = undefined, .cache = undefined, .depth = depth, .mode = mode };
            // MLX's cache emptied first: a buffer it holds would serve one of the lane's arrays at the cached buffer's
            // size (up to two pages more), and the lane's bytes are billed at their own.
            _ = mlx.mlx_clear_cache();
            var active0: usize = 0;
            _ = mlx.mlx_get_active_memory(&active0);
            const use_q4 = quant4 and kind == .affine;
            self.head = try Head.bind(g, &self.weights, c, use_q4, diag);
            errdefer self.head.deinit(g);
            self.bank = try Bank.open(gpa, io, dir, c, &self.weights, diag);
            errdefer self.bank.deinit();
            self.cache = try graph.Cache.init(gpa, &self.cfg1, cap);
            // The residents resident now (a lazy load would land in the first round), and their bytes as MLX counts them.
            try self.weights.materialize();
            if (use_q4) _ = mlx.mlx_clear_cache();
            var active1: usize = 0;
            _ = mlx.mlx_get_active_memory(&active1);
            self.measured_bytes = active1 -| active0;
            log.info("glm_moe_dsa: MTP lane depth {d}, acceptance {s}, quant4={s}, {d} residents ({s}), {d} B resident with its experts (measured)\n", .{ depth, sdk.acceptance.name(mode), if (use_q4) "on" else "off", self.weights.count(), path, self.measured_bytes });
            return self;
        }

        pub fn deinit(self: *Self, g: *G) void {
            if (self.pending) |p| g.release(p);
            self.cache.deinit(g);
            self.bank.deinit();
            self.head.deinit(g);
            self.weights.deinit();
            self.gpa.destroy(self);
        }

        /// The pairs appended plus the positions pending: the target length the lane tracks.
        pub fn tracked(self: *const Self) u64 {
            return @as(u64, self.cache.len) + self.n_pending;
        }

        /// The final-normed hidden `[rows, hidden]` of the target positions after the tracked ones, pending. Past
        /// `max_pending` serial positions (a request the lane does not draft) the lane stops tracking: the rows are
        /// dropped and `tracked` stays behind the target.
        pub fn pend(self: *Self, g: *G, target_len: u64, hidden: T, rows: u32, serial: bool) !void {
            if (self.tracked() + rows != target_len) return;
            if (serial and self.n_pending + rows > max_pending) {
                if (!self.untracked_logged) log.info("glm_moe_dsa: MTP lane: {d} serial steps past its last round, the lane stops tracking this request\n", .{self.n_pending});
                self.untracked_logged = true;
                return;
            }
            const m = g.mark();
            defer g.resetTo(m);
            const had_pending = self.pending != null;
            const all = if (self.pending) |p| try g.concat(&.{ p, hidden }, 0) else hidden;
            const kept = g.keep(all);
            if (had_pending or serial) try g.evalAll(&.{kept});
            if (self.pending) |p| g.release(p);
            self.pending = kept;
            self.n_pending += rows;
        }

        /// The pairs input `eh_proj(cat[enorm(embed(tokens)), hnorm(hidden)])` `[n, hidden]`.
        fn input(self: *const Self, g: *G, tw: *const graph.Weights, tokens: []const u32, hidden: T) !T {
            const c = &self.cfg1;
            const e = try graph.rmsNorm(g, try graph.embed(g, tw, tokens), self.head.enorm, c.rms_norm_eps);
            const hn = try graph.rmsNorm(g, try g.astype(hidden, g.dtypeOf(e)), self.head.hnorm, c.rms_norm_eps);
            return graph.qlinear(g, try g.concat(&.{ e, hn }, 1), self.head.eh_proj);
        }

        /// The pending pairs whose next token `tokens` gives (`tokens[i]` follows pending row i), at most
        /// `tokens.len`, appended in chunks of `append_rows`; the rest stay pending.
        pub fn append(self: *Self, g: *G, tw: *const graph.Weights, tokens: []const u32) !void {
            try self.appendOpt(g, tw, tokens, true);
        }

        fn appendOpt(self: *Self, g: *G, tw: *const graph.Weights, tokens: []const u32, sync_end: bool) !void {
            const n: u32 = @intCast(@min(tokens.len, self.n_pending));
            if (n == 0) return;
            const lw = &self.head.layer;
            var at: u32 = 0;
            while (at < n) {
                const end = @min(at + append_rows, n);
                const m = g.mark();
                defer g.resetTo(m);
                const x = try self.input(g, tw, tokens[at..end], try graph.rowSlice(g, self.pending.?, @intCast(at), @intCast(end)));
                const a_in = try graph.rmsNorm(g, x, lw.input_norm, self.cfg1.rms_norm_eps);
                const k = try graph.keysOf(g, &self.cfg1, lw, a_in, self.cache.len, end - at);
                try self.cache.append(g, 0, k.latent, k.k_pe, k.index);
                self.cache.commit(end - at);
                if (sync_end or end < n) {
                    var bufs: [4]T = undefined;
                    try g.evalAll(self.cache.buffers(0, &bufs));
                }
                at = end;
            }
            const m = g.mark();
            defer g.resetTo(m);
            const old = self.pending.?;
            self.pending = if (n == self.n_pending) null else g.keep(try rowCopy(g, old, n, self.n_pending));
            if (sync_end) if (self.pending) |p| try g.evalAll(&.{p});
            g.release(old);
            self.n_pending -= n;
        }

        /// The layer's output for one row `x [1, hidden]` with precomputed query `q` over the cache as it stands.
        fn rowWithQuery(self: *const Self, g: *G, x: T, q: graph.Query, topk: ?T) !T {
            const c = &self.cfg1;
            const lw = &self.head.layer;
            const o = try graph.absorbedRowFast(g, c, lw, q.q_nope, q.q_pe, try self.cache.latentView(g, 0), try self.cache.ropeView(g, 0), topk, self.fused_attn, self.exact_attn_nax);
            const attn = try graph.qlinear(g, try g.reshape(try g.transposeAxes(o, &.{ 0, 2, 1, 3 }), &.{ 1, @as(c_int, @intCast(c.n_heads * c.v_head_dim)) }), lw.o);
            const h1 = try g.add(x, attn);
            const x2 = try graph.rmsNorm(g, h1, lw.post_norm, c.rms_norm_eps);
            const r = try graph.routeRow(g, c, lw.router.?, x2, self.router);
            const f = try g.add(try self.bank.moe(g, x2, r.indices, r.weights), try graph.mlp(g, lw.shared.?, x2));
            return g.add(h1, f);
        }

        /// The layer's output for one row `x [1, hidden]` at position `pos` over the cache as it stands, with the
        /// selection `topk` (null: every key).
        fn row(self: *const Self, g: *G, x: T, pos: u32, topk: ?T) !T {
            const c = &self.cfg1;
            const lw = &self.head.layer;
            const a_in = try graph.rmsNorm(g, x, lw.input_norm, c.rms_norm_eps);
            const q = try graph.queryOf(g, c, lw, a_in, pos, 1);
            return self.rowWithQuery(g, x, q, topk);
        }

        /// The selection of `cache`'s last pair's row using already-computed `(a_in, iq)` (eliminates duplicate
        /// `rmsNorm` + `queryOf` on draft step 0!); kept, the caller releases it.
        fn ownSelectionFromCache(self: *const Self, g: *G, a: std.mem.Allocator, cache: *graph.Cache, a_in: T, iq: T, pos: u32) !?T {
            const c = &self.cfg1;
            const lw = &self.head.layer;
            var carry = try graph.Carry.init(a, c, 1, pos + 1, false);
            defer carry.deinit(g);
            if (self.topk) |tk| if (tk.idx_score and pos + 1 > c.index_topk) {
                const ih: f64 = @floatFromInt(c.index_n_heads);
                const ihd: f64 = @floatFromInt(c.index_head_dim);
                const wts = try g.mul(try g.astype(try graph.ixLinear(g, a_in, lw.indexer.?.weights_proj), .float32), try g.scalar(std.math.pow(f64, ih, -0.5) * std.math.pow(f64, ihd, -0.5), .float32));
                const scores = try tk.scoreRows(g, iq, wts, try cache.indexView(g, 0), pos);
                const kk: c_int = @intCast(c.index_topk);
                const ids = if (tk.parallel and pos + 1 >= tk.parallel_from)
                    try g.reshape(try tk.selectRow(g, try g.reshape(scores, &.{ 1, 1, 1, @intCast(pos + 1) }), c.index_topk), &.{ 1, 1, 1, kk })
                else
                    try g.reshape(try tk.topk(g, scores, c.index_topk), &.{ 1, 1, 1, kk });
                return g.keep(ids);
            };
            try graph.select(g, c, lw.indexer.?, a_in, iq, try cache.indexView(g, 0), null, pos, 1, &carry, self.topk);
            return if (carry.topk[0]) |t| g.keep(t) else null;
        }

        fn ownSelectionFrom(self: *Self, g: *G, a: std.mem.Allocator, a_in: T, iq: T, pos: u32) !?T {
            return self.ownSelectionFromCache(g, a, &self.cache, a_in, iq, pos);
        }

        /// Per-slot inputs/state for `draftBatch`.
        pub const BatchSlot = struct {
            cache: *graph.Cache,
            pending: *?T,
            n_pending: *u32,
            after: []const u32,
            t1: u32,
            max_depth: u32,
            out: []u32,
            top_p: *[max_depth]f32,
        };

        /// Append pending pairs for an arbitrary slot cache/pending pair without syncing the final chunk.
        fn appendSlotOpt(self: *const Self, g: *G, tw: *const graph.Weights, cache: *graph.Cache, pending: *?T, n_pending: *u32, tokens: []const u32) !void {
            const n: u32 = @intCast(@min(tokens.len, n_pending.*));
            if (n == 0) return;
            const lw = &self.head.layer;
            var at: u32 = 0;
            while (at < n) {
                const end = @min(at + append_rows, n);
                const m = g.mark();
                defer g.resetTo(m);
                const x = try self.input(g, tw, tokens[at..end], try graph.rowSlice(g, pending.*.?, @intCast(at), @intCast(end)));
                const a_in = try graph.rmsNorm(g, x, lw.input_norm, self.cfg1.rms_norm_eps);
                const k = try graph.keysOf(g, &self.cfg1, lw, a_in, cache.len, end - at);
                try cache.append(g, 0, k.latent, k.k_pe, k.index);
                cache.commit(end - at);
                if (end < n) {
                    var bufs: [4]T = undefined;
                    try g.evalAll(cache.buffers(0, &bufs));
                }
                at = end;
            }
            const m = g.mark();
            defer g.resetTo(m);
            const old = pending.*.?;
            pending.* = if (n == n_pending.*) null else g.keep(try rowCopy(g, old, n, n_pending.*));
            g.release(old);
            n_pending.* -= n;
        }

        /// Batched depth-by-depth MTP drafting across `1..8` active slots: shares `eh_proj`, `o_proj`, router,
        /// MTP MoE experts, shared MLP, and the 475 MB `lm_head` across all active slots at each depth step
        /// (1 `evalAll` per depth step instead of `N * depth`). Spends up to `base_budget` draft rows at normal
        /// adaptive thresholds, plus up to `bonus_budget` extra rows (past `R = 8`) strictly for high-confidence
        /// extensions (`cum_p >= bonus_min_cum_p`) so 744B MoE never wastes unique-expert bandwidth on low-p drafts.
        pub fn draftBatch(
            self: *Self,
            g: *G,
            a: std.mem.Allocator,
            tw: *const graph.Weights,
            slots: []BatchSlot,
            base_budget: u32,
            bonus_budget: u32,
            bonus_min_cum_p: f32,
            out_depths: []u32,
        ) !void {
            const n = slots.len;
            std.debug.assert(n >= 1 and n <= 8 and out_depths.len == n);
            @memset(out_depths, 0);
            if (base_budget == 0 and bonus_budget == 0) return;

            const c = &self.cfg1;
            const lw = &self.head.layer;
            const m0 = g.mark();
            defer g.resetTo(m0);

            var x_cur: [8]?T = @splat(null);
            defer for (x_cur[0..n]) |xo| if (xo) |arr| g.release(arr);
            var q0: [8]graph.Query = undefined;
            var topk: [8]?T = @splat(null);
            defer for (topk[0..n]) |to| if (to) |arr| g.release(arr);
            var pos: [8]u32 = @splat(0);
            var active_mask: [8]bool = @splat(false);
            var max_d: u32 = 0;

            // 1. Append each eligible slot's pending pairs into its MTP KV cache, sharing `eh_proj` when all fit.
            var all_small = true;
            var tot_pend: usize = 0;
            var n_elig: usize = 0;
            for (slots) |sl| {
                if (sl.max_depth == 0) continue;
                std.debug.assert(sl.after.len + 1 == sl.n_pending.* and sl.out.len >= sl.max_depth);
                n_elig += 1;
                tot_pend += sl.n_pending.*;
                if (sl.n_pending.* > append_rows) all_small = false;
            }
            if (n_elig == 0) return;

            if (all_small and tot_pend <= 8 * append_rows) {
                const flat_toks = try a.alloc(u32, tot_pend);
                defer a.free(flat_toks);
                var pend_arrs: [8]T = undefined;
                var np_arr: usize = 0;
                var off: usize = 0;
                for (slots) |sl| {
                    if (sl.max_depth == 0) continue;
                    @memcpy(flat_toks[off .. off + sl.after.len], sl.after);
                    flat_toks[off + sl.after.len] = sl.t1;
                    off += sl.n_pending.*;
                    pend_arrs[np_arr] = sl.pending.*.?;
                    np_arr += 1;
                }
                const flat_pend = if (np_arr == 1) pend_arrs[0] else try g.concat(pend_arrs[0..np_arr], 0);
                const x_all = try self.input(g, tw, flat_toks, flat_pend);
                const a_all = try graph.rmsNorm(g, x_all, lw.input_norm, c.rms_norm_eps);
                off = 0;
                for (slots, 0..) |sl, i| {
                    if (sl.max_depth == 0) continue;
                    const np: u32 = sl.n_pending.*;
                    const lo: c_int = @intCast(off);
                    const hi: c_int = @intCast(off + np);
                    const x_sl = try graph.rowSlice(g, x_all, lo, hi);
                    const a_sl = try graph.rowSlice(g, a_all, lo, hi);
                    const k = try graph.keysOf(g, c, lw, a_sl, sl.cache.len, np);
                    try sl.cache.append(g, 0, k.latent, k.k_pe, k.index);
                    sl.cache.commit(np);
                    g.release(sl.pending.*.?);
                    sl.pending.* = null;
                    sl.n_pending.* = 0;
                    const last_i: c_int = @intCast(np - 1);
                    x_cur[i] = g.keep(try graph.rowSlice(g, x_sl, last_i, last_i + 1));
                    const a_last = try graph.rowSlice(g, a_sl, last_i, last_i + 1);
                    pos[i] = sl.cache.len - 1;
                    q0[i] = try graph.queryOf(g, c, lw, a_last, pos[i], 1);
                    topk[i] = try self.ownSelectionFromCache(g, a, sl.cache, a_last, q0[i].iq.?, pos[i]);
                    active_mask[i] = true;
                    max_d = @max(max_d, sl.max_depth);
                    off += np;
                }
            } else {
                for (slots, 0..) |sl, i| {
                    if (sl.max_depth == 0) continue;
                    const tokens = try a.alloc(u32, sl.n_pending.*);
                    defer a.free(tokens);
                    @memcpy(tokens[0..sl.after.len], sl.after);
                    tokens[sl.after.len] = sl.t1;
                    try self.appendSlotOpt(g, tw, sl.cache, sl.pending, sl.n_pending, tokens[0 .. tokens.len - 1]);
                    const x_last = try self.input(g, tw, tokens[tokens.len - 1 ..], sl.pending.*.?);
                    const a_last = try graph.rmsNorm(g, x_last, lw.input_norm, c.rms_norm_eps);
                    const k = try graph.keysOf(g, c, lw, a_last, sl.cache.len, 1);
                    try sl.cache.append(g, 0, k.latent, k.k_pe, k.index);
                    sl.cache.commit(1);
                    g.release(sl.pending.*.?);
                    sl.pending.* = null;
                    sl.n_pending.* = 0;
                    x_cur[i] = g.keep(x_last);
                    pos[i] = sl.cache.len - 1;
                    q0[i] = try graph.queryOf(g, c, lw, a_last, pos[i], 1);
                    topk[i] = try self.ownSelectionFromCache(g, a, sl.cache, a_last, q0[i].iq.?, pos[i]);
                    active_mask[i] = true;
                    max_d = @max(max_d, sl.max_depth);
                }
            }

            // 2. Depth-by-depth batched MTP steps across active slots (1 `evalAll` per depth step).
            const adaptive = self.adaptive_p != null or self.adaptive_cum_p != null;
            const want_p = (comptime histograms) or adaptive or bonus_budget > 0;
            var cum_p: [8]f32 = @splat(1.0);
            var base_rem: u32 = base_budget;
            var bonus_rem: u32 = bonus_budget;

            for (0..max_d) |step| {
                const s: u32 = @intCast(step);
                var act: [8]usize = undefined;
                var act_n: usize = 0;
                for (0..n) |i| {
                    if (active_mask[i] and s < slots[i].max_depth) {
                        act[act_n] = i;
                        act_n += 1;
                    }
                }
                if (act_n == 0 or (base_rem == 0 and bonus_rem == 0)) break;

                // Sort descending by cum_p (preserves slot order on ties), then admit up to `base_rem` slots
                // plus up to `bonus_rem` high-confidence extensions (`step > 0 and cum_p >= bonus_min_cum_p`).
                for (1..act_n) |ii| {
                    const key = act[ii];
                    const kp = cum_p[key];
                    var jj = ii;
                    while (jj > 0 and cum_p[act[jj - 1]] < kp) : (jj -= 1) {
                        act[jj] = act[jj - 1];
                    }
                    act[jj] = key;
                }
                var kept_n: usize = 0;
                var b_use: u32 = 0;
                var x_use: u32 = 0;
                for (act[0..act_n]) |idx| {
                    if (b_use < base_rem) {
                        act[kept_n] = idx;
                        kept_n += 1;
                        b_use += 1;
                    } else if (x_use < bonus_rem and step > 0 and cum_p[idx] >= bonus_min_cum_p) {
                        act[kept_n] = idx;
                        kept_n += 1;
                        x_use += 1;
                    } else {
                        active_mask[idx] = false;
                    }
                }
                act_n = kept_n;
                if (act_n == 0) break;

                const ms = g.mark();
                defer g.resetTo(ms);

                var x_list: [8]T = undefined;
                var o_list: [8]T = undefined;
                for (act[0..act_n], 0..) |idx, k| {
                    const x_i = x_cur[idx].?;
                    x_list[k] = x_i;
                    const q = if (step == 0) q0[idx] else blk: {
                        const a_in = try graph.rmsNorm(g, x_i, lw.input_norm, c.rms_norm_eps);
                        break :blk try graph.queryOf(g, c, lw, a_in, pos[idx] + s, 1);
                    };
                    const o = try graph.absorbedRowFast(
                        g,
                        c,
                        lw,
                        q.q_nope,
                        q.q_pe,
                        try slots[idx].cache.latentView(g, 0),
                        try slots[idx].cache.ropeView(g, 0),
                        topk[idx],
                        self.fused_attn,
                        self.exact_attn_nax,
                    );
                    o_list[k] = try g.reshape(
                        try g.transposeAxes(o, &.{ 0, 2, 1, 3 }),
                        &.{ 1, @as(c_int, @intCast(c.n_heads * c.v_head_dim)) },
                    );
                }

                const x_bat = if (act_n == 1) x_list[0] else try g.concat(x_list[0..act_n], 0);
                const o_bat = if (act_n == 1) o_list[0] else try g.concat(o_list[0..act_n], 0);
                const attn_bat = try graph.qlinear(g, o_bat, lw.o);
                const h1_bat = try g.add(x_bat, attn_bat);
                const x2_bat = try graph.rmsNorm(g, h1_bat, lw.post_norm, c.rms_norm_eps);
                const r_bat = try graph.routeRow(g, c, lw.router.?, x2_bat, self.router);
                const f_bat = try g.add(try self.bank.moe(g, x2_bat, r_bat.indices, r_bat.weights), try graph.mlp(g, lw.shared.?, x2_bat));
                const h_bat = try g.add(h1_bat, f_bat);
                const normed_bat = g.keep(try graph.rmsNorm(g, h_bat, self.head.head_norm, c.rms_norm_eps));
                defer g.release(normed_bat);
                const lg_bat = try graph.qlinear(g, normed_bat, tw.lm_head);
                const lf_bat = try g.astype(lg_bat, .float32);
                const am_bat = try g.argmax(lf_bat, 1);

                var toks: [8]u32 = undefined;
                var tps: [8]f32 = @splat(1.0);
                if (want_p) {
                    const top_bat = try g.exp(try g.sub(try g.max(lf_bat, 1, false), try g.logsumexp(lf_bat, 1, false)));
                    try g.evalAll(&.{ am_bat, top_bat, normed_bat });
                    _ = try g.hostF32(top_bat, tps[0..act_n]);
                } else {
                    try g.evalAll(&.{ am_bat, normed_bat });
                }
                _ = try g.hostU32(am_bat, toks[0..act_n]);

                var next_idxs: [8]usize = undefined;
                var next_rows: [8]usize = undefined;
                var next_toks: [8]u32 = undefined;
                var next_n: usize = 0;

                base_rem -= b_use;
                bonus_rem -= x_use;

                for (act[0..act_n], 0..) |idx, k| {
                    slots[idx].out[step] = toks[k];
                    if (want_p) slots[idx].top_p[step] = tps[k];
                    out_depths[idx] = s + 1;
                    if (s + 1 >= slots[idx].max_depth) {
                        active_mask[idx] = false;
                        continue;
                    }
                    cum_p[idx] *= tps[k];
                    if (adaptive) {
                        const low_step = self.adaptive_p != null and tps[k] < self.adaptive_p.?;
                        const low_cum = self.adaptive_cum_p != null and (step >= 1 or self.adaptive_p == null) and cum_p[idx] < self.adaptive_cum_p.?;
                        if (low_step or low_cum) {
                            active_mask[idx] = false;
                            continue;
                        }
                    }
                    if (base_rem == 0 and (bonus_rem == 0 or cum_p[idx] < bonus_min_cum_p)) {
                        active_mask[idx] = false;
                        continue;
                    }
                    next_idxs[next_n] = idx;
                    next_rows[next_n] = k;
                    next_toks[next_n] = toks[k];
                    next_n += 1;
                }

                if (next_n > 0 and s + 1 < max_d and (base_rem > 0 or bonus_rem > 0)) {
                    const next_normed = if (next_n == act_n) normed_bat else blk: {
                        var nr_arr: [8]T = undefined;
                        for (next_rows[0..next_n], 0..) |rk, j| {
                            const rci: c_int = @intCast(rk);
                            nr_arr[j] = try graph.rowSlice(g, normed_bat, rci, rci + 1);
                        }
                        break :blk if (next_n == 1) nr_arr[0] else try g.concat(nr_arr[0..next_n], 0);
                    };
                    const next_x = try self.input(g, tw, next_toks[0..next_n], next_normed);
                    for (next_idxs[0..next_n], 0..) |idx, j| {
                        const jci: c_int = @intCast(j);
                        const row_j = if (next_n == 1) next_x else try graph.rowSlice(g, next_x, jci, jci + 1);
                        const kept = g.keep(row_j);
                        if (x_cur[idx]) |old| g.release(old);
                        x_cur[idx] = kept;
                    }
                }
            }

            // 3. Kick off async evaluation of every updated MTP cache buffer.
            for (slots) |sl| {
                if (sl.max_depth == 0) continue;
                var bufs: [4]T = undefined;
                try g.asyncEval(sl.cache.buffers(0, &bufs));
            }
        }

        /// A round's drafts after `t1` (the token after the target's last position): the pending pairs appended (their
        /// tokens `after` then `t1`), the first step on the last of them, then up to `depth - 1` steps on the drafts
        /// (stopping early when confidence-gated adaptive depth triggers). Returns the actual number of tokens drafted
        /// (`1..depth`).
        pub fn draft(self: *Self, g: *G, a: std.mem.Allocator, tw: *const graph.Weights, after: []const u32, t1: u32, depth: u32, out: []u32, force: []const u32, logits_out: ?[]f32) !u32 {
            std.debug.assert(after.len + 1 == self.n_pending and out.len >= depth and depth >= 1);
            const tokens = try a.alloc(u32, self.n_pending);
            defer a.free(tokens);
            @memcpy(tokens[0..after.len], after);
            tokens[after.len] = t1;
            const c = &self.cfg1;
            const lw = &self.head.layer;
            const m0 = g.mark();
            defer g.resetTo(m0);
            var x: T = undefined;
            var a_in: T = undefined;
            if (tokens.len >= 2 and tokens.len <= append_rows and force.len == 0 and logits_out == null) {
                // Batch all pending pairs (usually 2..6 rows) into ONE `eh_proj` + `kv_a` + `wk` pass (saves 152 MB BF16/round!).
                const n_all: u32 = @intCast(tokens.len);
                const x_all = try self.input(g, tw, tokens, self.pending.?);
                const a_all = try graph.rmsNorm(g, x_all, lw.input_norm, c.rms_norm_eps);
                const k = try graph.keysOf(g, c, lw, a_all, self.cache.len, n_all);
                try self.cache.append(g, 0, k.latent, k.k_pe, k.index);
                self.cache.commit(n_all);
                g.release(self.pending.?);
                self.pending = null;
                self.n_pending = 0;
                const last_i: c_int = @intCast(n_all - 1);
                x = try graph.rowSlice(g, x_all, last_i, last_i + 1);
                a_in = try graph.rowSlice(g, a_all, last_i, last_i + 1);
            } else {
                // Every pending pair but the last leaves only its keys; the last one's row is the first step's.
                // Keep append lazy so step 0's single `evalAll` fuses KV append + step 0 forward with 0 extra host syncs.
                try self.appendOpt(g, tw, tokens[0 .. tokens.len - 1], false);
                x = try self.input(g, tw, tokens[tokens.len - 1 ..], self.pending.?);
                a_in = try graph.rmsNorm(g, x, lw.input_norm, c.rms_norm_eps);
                const k = try graph.keysOf(g, c, lw, a_in, self.cache.len, 1);
                try self.cache.append(g, 0, k.latent, k.k_pe, k.index);
                self.cache.commit(1);
                g.release(self.pending.?);
                self.pending = null;
                self.n_pending = 0;
            }
            const pos = self.cache.len - 1;
            // Compute step 0's query ONCE and reuse it for both ownSelection and step 0's attention!
            const q0 = try graph.queryOf(g, c, lw, a_in, pos, 1);
            const topk = try self.ownSelectionFrom(g, a, a_in, q0.iq.?, pos);
            defer if (topk) |t| g.release(t);
            const vocab: usize = c.vocab_size;
            const adaptive = (self.adaptive_p != null or self.adaptive_cum_p != null) and force.len == 0 and logits_out == null;
            const want_p = (comptime histograms) or adaptive;
            var cum_p: f32 = 1.0;
            var drafted: u32 = 0;
            for (0..depth) |step| {
                const s: u32 = @intCast(step);
                const h = if (step == 0) try self.rowWithQuery(g, x, q0, topk) else try self.row(g, x, pos + s, topk);
                const normed = g.keep(try graph.rmsNorm(g, h, self.head.head_norm, c.rms_norm_eps));
                defer g.release(normed);
                const lg = try graph.qlinear(g, normed, tw.lm_head);
                if (logits_out) |lo| _ = try g.hostF32(try g.astype(lg, .float32), lo[step * vocab ..][0..vocab]);
                const lf = try g.reshape(try g.astype(lg, .float32), &.{-1});
                const am = try g.argmax(lf, 0);
                var tok: [1]u32 = undefined;
                var step_p: f32 = 1.0;
                if (want_p) {
                    const top = try g.exp(try g.sub(try g.max(lf, 0, false), try g.logsumexp(lf, 0, false)));
                    try g.evalAll(&.{ am, top });
                    var tp: [1]f32 = undefined;
                    _ = try g.hostF32(top, &tp);
                    step_p = tp[0];
                    self.top_p[step] = step_p;
                } else try g.evalAll(&.{am});
                _ = try g.hostU32(am, &tok);
                out[step] = if (step < force.len) force[step] else tok[0];
                drafted = s + 1;
                if (step + 1 < depth) {
                    if (adaptive) {
                        cum_p *= step_p;
                        const low_step = self.adaptive_p != null and step_p < self.adaptive_p.?;
                        // When both `adaptive_p` and `adaptive_cum_p` are set, `adaptive_p` gates step 0 -> 1 (d=1 vs d=2)
                        // while `adaptive_cum_p` gates deeper extensions (d=3..5) so confident d=2 stays fast while
                        // super-confident runs extend opportunistically.
                        const low_cum = self.adaptive_cum_p != null and (step >= 1 or self.adaptive_p == null) and cum_p < self.adaptive_cum_p.?;
                        if (low_step or low_cum) break;
                    }
                    x = try self.input(g, tw, out[step..][0..1], normed);
                }
            }
            var bufs: [4]T = undefined;
            try g.asyncEval(self.cache.buffers(0, &bufs));
            return drafted;
        }

        /// The lane's part of a prefix restore: `n` target positions match the new prompt, and the target keeps all
        /// `n` (what a serial decode keeps: the draft lane never moves the target's prefix, so the drafted output
        /// stays the non-drafted one token for token). The lane keeps its pairs before n - 1 (pair n - 1 was formed
        /// with the old token after the match) and the pending rows it holds up to n; a position in [its pairs +
        /// pending, n) whose final-normed hidden it no longer holds is pended as a zero stand-in (it only shapes the
        /// drafts, which the target verifies), up to `max_pending` of them; past that the lane stops tracking the
        /// request (its rounds draft nothing: serial). Returns `n`.
        pub fn keepFor(self: *Self, g: *G, n: u64) u64 {
            const p: u64 = self.cache.len;
            const keep_pairs: u64 = if (n == 0) 0 else @min(p, n - 1);
            self.cache.truncateTo(@intCast(keep_pairs));
            // The real hidden rows still useful: pending row i is position p + i (none once a pair was dropped).
            const have: u64 = if (p > keep_pairs) 0 else @min(self.n_pending, n - keep_pairs);
            const gap: u64 = n - keep_pairs - have;
            const m = g.mark();
            defer g.resetTo(m);
            const old = self.pending;
            var next: ?T = null;
            if (have > 0) next = if (have == self.n_pending) old.? else (rowCopy(g, old.?, 0, @intCast(have)) catch null);
            if (have > 0 and next == null) {
                self.dropPending(g);
                return n;
            }
            if (gap > max_pending) {
                // Untracked: tracked() stays below the target, so pend() and the rounds leave the request serial.
                self.dropPending(g);
                if (!self.untracked_logged) log.info("glm_moe_dsa: MTP lane: a prefix of {d} positions, {d} past what the lane holds: it does not draft this request\n", .{ n, gap });
                self.untracked_logged = true;
                return n;
            }
            if (gap > 0) {
                const dt = if (old) |x| g.dtypeOf(x) else .bfloat16;
                const z = g.zeros(&.{ @intCast(gap), @intCast(self.cfg1.hidden_size) }, dt) catch {
                    self.dropPending(g);
                    return n;
                };
                next = if (next) |x| (g.concat(&.{ x, z }, 0) catch null) else z;
            }
            if (next) |x| {
                const kept = g.keep(x);
                g.evalAll(&.{kept}) catch {};
                if (old) |o| g.release(o);
                self.pending = kept;
            } else {
                if (old) |o| g.release(o);
                self.pending = null;
            }
            self.n_pending = @intCast(have + gap);
            self.untracked_logged = false;
            return n;
        }

        fn dropPending(self: *Self, g: *G) void {
            if (self.pending) |x| g.release(x);
            self.pending = null;
            self.n_pending = 0;
        }

        pub fn line(self: *const Self) Line {
            return .{ .depth = self.depth, .mode = sdk.acceptance.name(self.mode), .delta = switch (self.mode) {
                .typical => |t| t.delta,
                else => 0,
            }, .c = self.counts };
        }
    };
}

/// Zero-cost suffix-lookup / Prompt Lookup Decoding (PLD): scans the most recent <= 8192 tokens of `history` backwards
/// for an exact 4-gram match ending with `t1` (`[h[n-3], h[n-2], h[n-1], t1]`), drafting 2..`max_draft` continuation
/// tokens in 0.00 ms GPU time (verified identically by the target model).
pub fn pldDraft(history: []const u32, t1: u32, max_draft: u32, out: []u32) u32 {
    const n = history.len;
    if (n < 6 or max_draft < 2 or out.len < max_draft) return 0;
    const g0 = history[n - 3];
    const g1 = history[n - 2];
    const g2 = history[n - 1];
    const min_i: usize = if (n > 32768) n - 32768 else 0;
    // Match window `[i, i+3]` ending at `i+3 <= n - 3` (leaving at least 2 continuation tokens after `i+3`).
    var i: usize = n - 6;
    while (true) {
        if (history[i + 3] == t1 and history[i + 2] == g2 and history[i + 1] == g1 and history[i] == g0) {
            const avail = n - (i + 4);
            const take: u32 = @intCast(@min(avail, max_draft));
            @memcpy(out[0..take], history[i + 4 ..][0..take]);
            return take;
        }
        if (i <= min_i) break;
        i -= 1;
    }
    return 0;
}

/// Rows [lo, hi) of `x` (its axis n - 2) as a copy, for the lane's pending rows: a slice's view keeps all of `x`
/// alive (one pending row would hold the prompt call's whole 16,387-row hidden into the decode).
fn rowCopy(g: *G, x: T, lo: u32, hi: u32) !T {
    return g.take(x, try g.arange(@floatFromInt(lo), @floatFromInt(hi), 1, .uint32), @intCast(g.shapeOf(x).n - 2));
}

const testing = std.testing;

test "glm mtp: the lane's kept pending rows are a copy: the rows' values, and the source's buffer leaves MLX's active memory at its release" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try G.init(testing.allocator, s);
    defer g.deinit();
    const rows = 4096;
    const hidden = 1024;
    const m = g.mark();
    const x = g.keep(try g.reshape(try g.arange(0, rows * hidden, 1, .float32), &.{ 1, rows, hidden }));
    try g.evalAll(&.{x});
    g.resetTo(m);
    var before: usize = 0;
    _ = mlx.mlx_get_active_memory(&before);
    const y = g.keep(try rowCopy(&g, x, rows - 2, rows));
    try g.evalAll(&.{y});
    g.resetTo(m);
    defer g.release(y);
    g.release(x);
    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    // the source's 16 MiB left (a view would keep them: no fall); the copy's two rows stay, rounded up by the allocator
    try testing.expect(before -| after >= rows * hidden * 4 / 2);
    var got: [2 * hidden]f32 = undefined;
    _ = try g.hostF32(try g.reshape(y, &.{-1}), &got);
    for (got, 0..) |v, i| try testing.expectEqual(@as(f32, @floatFromInt((rows - 2) * hidden + i)), v);
    g.resetTo(m);
}

test "glm mtp: the route limit gives depth 5; the MTP layer config is one full, routed layer" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    try testing.expectEqual(@as(u32, 5), max_depth);
    var c = try glm.Config.parse(testing.allocator, try tinyText(), null, null);
    defer c.deinit(testing.allocator);
    const m = layerConfig(&c);
    try testing.expectEqual(@as(u32, 1), m.n_layers);
    try testing.expect(m.isFull(0) and m.isSparse(0));
    try testing.expectEqual(@as(u32, 1), m.nSparse());
}

test "glm mtp: the release's MTP residents (23 BF16 tensors, the box's file) pass the spec; the config's flags gate the lane" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const text = try glm.testConfigJson(testing.allocator, "");
    defer testing.allocator.free(text);
    var c = try glm.Config.parse(testing.allocator, text, &glm.glm53, null);
    defer c.deinit(testing.allocator);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const spec = try residentSpec(arena.allocator(), &c, .exl3);
    try testing.expectEqual(@as(usize, 23), spec.len);
    var bytes: u64 = 0;
    for (spec) |p| {
        var n: u64 = 2;
        for (p.shapeOf()) |d| n *= d;
        bytes += n;
    }
    // The box's mtp-residents.safetensors: 578,488,832 tensor bytes (the bias F32: 256 x 4 for 256 x 2 here).
    try testing.expectEqual(@as(u64, 578_488_832 - 512), bytes);
    try testing.expectEqualStrings("model.layers.78.enorm.weight", spec[0].name);
    try checkConfig(&c, 5, null);
    var no = c;
    no.index_share_mtp = false;
    try checkConfig(&no, 1, null);
    var diag: Diag = .{};
    try testing.expectError(error.MtpConfig, checkConfig(&no, 2, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "index_share_for_mtp_iteration") != null);
    no.n_nextn = 0;
    try testing.expectError(error.MtpConfig, checkConfig(&no, 1, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "num_nextn_predict_layers") != null);
}

test "glm mtp: a pack whose conversion stripped the MTP layer (num_nextn_predict_layers 0, mlx-community's) takes the lane's fields from the release's config.json beside the layer; other dims or no file refused by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    const io = testing.io;
    const text = try glm.testConfigJson(a, "");
    defer a.free(text);
    var c = try glm.Config.parse(a, text, &glm.glm53, null);
    defer c.deinit(a);
    // The served snapshot's config: no MTP layer.
    var stripped = c;
    stripped.n_nextn = 0;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [512]u8 = undefined;
    const dir = try @import("bank.zig").tmpRoot(&tmp, &rbuf);
    var diag: Diag = .{};
    // No mtp/config.json: the snapshot's own fields, refused.
    try testing.expectError(error.MtpConfig, checkConfigAt(a, io, dir, &stripped, 1, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "num_nextn_predict_layers is 0") != null);
    try tmp.dir.createDirPath(io, dir_name);
    // The release's config (GLM-5.3 at ba32f8c1: one MTP layer, the selection shared): depth 1 to 5 pass.
    try tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/" ++ release_config_file, .data = text });
    for (1..max_depth + 1) |d| try checkConfigAt(a, io, dir, &stripped, @intCast(d), null);
    // A config of other dims (another release's layer): refused by name, whatever its MTP fields say.
    const other = try std.mem.replaceOwned(u8, a, text, "\"hidden_size\":6144", "\"hidden_size\":5120");
    defer a.free(other);
    try testing.expect(!std.mem.eql(u8, other, text));
    try tmp.dir.writeFile(io, .{ .sub_path = dir_name ++ "/" ++ release_config_file, .data = other });
    try testing.expectError(error.MtpConfig, checkConfigAt(a, io, dir, &stripped, 1, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "the release's dims are not the pack's") != null);
    // A pack whose own config has the layer never reads the file.
    try checkConfigAt(a, io, dir, &c, 3, null);
}

var tiny_text_buf: [8192]u8 = undefined;

fn tinyText() ![]const u8 {
    var fba = std.heap.FixedBufferAllocator.init(&tiny_text_buf);
    return glm.tinyConfigJson(fba.allocator(), glm.tiny_quant);
}

test "glm mtp: the request's line (the ABBA harness reads it): depth, acceptance, rounds, drafted, accepted, rate, per round, tok/s" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const l: Line = .{ .depth = 3, .mode = "exact", .delta = 0, .c = .{ .rounds = 348, .drafted = 1042, .accepted = 676, .generated = 1024, .wall_ns = 207_560_000_000, .draft_ns = 9_000_000_000, .verify_ns = 190_000_000_000, .peak_rise = 312_400_000, .verify_bytes = 2_100_000_000_000, .rejected_bytes = 230_000_000_000, .decided = .{ 9, 0, 0, 0, 0, 0, 0, 0, 30, 990 }, .accepted_by_p = .{ 1, 0, 0, 0, 0, 0, 0, 0, 20, 655 } } };
    const s = try std.fmt.allocPrint(testing.allocator, "{f}", .{l});
    defer testing.allocator.free(s);
    try testing.expectEqualStrings("glm_moe_dsa: mtp depth 3 acceptance exact: 348 rounds (0 without drafts), 1042 drafted, 676 accepted (64.9%), 1.94 accepted / 2.94 tokens per round, 1024 tokens in 207.56 s (4.9 tok/s; drafts 9.00 s, verify 190.00 s; round peak 312 MB), verify reads 2100.00 GB (2.051 GB per emitted token), 230.00 GB of it for rejected rows only", s);
    const ps = try std.fmt.allocPrint(testing.allocator, "{f}", .{ProbLine{ .c = l.c }});
    defer testing.allocator.free(ps);
    try testing.expectEqualStrings("glm_moe_dsa: mtp acceptance by the head's top probability (accepted / decided): 0.0 1/9, 0.1 0/0, 0.2 0/0, 0.3 0/0, 0.4 0/0, 0.5 0/0, 0.6 0/0, 0.7 0/0, 0.8 20/30, 0.9 655/990", ps);
    try testing.expectEqual(@as(usize, 0), tenth(0.0999));
    try testing.expectEqual(@as(usize, 1), tenth(0.1));
    try testing.expectEqual(@as(usize, 9), tenth(1.0));
    const t: Line = .{ .depth = 2, .mode = "typical", .delta = 0.3, .c = .{ .rounds = 2, .drafted = 4, .accepted = 3, .generated = 5, .wall_ns = 1_000_000_000 } };
    const u = try std.fmt.allocPrint(testing.allocator, "{f}", .{t});
    defer testing.allocator.free(u);
    try testing.expect(std.mem.startsWith(u8, u, "glm_moe_dsa: mtp depth 2 acceptance typical (delta 0.3): 2 rounds"));
}

test "glm mtp: the pack's mtp/ opens under the trunk bank's rules: the MTP layer's two bank layers, its experts map, the refusals by name" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const a = testing.allocator;
    var c = try glm.Config.parse(a, try tinyText(), null, null);
    defer c.deinit(a);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [512]u8 = undefined;
    const root = try exl3.tmpRoot(&tmp, &rbuf);
    const img = try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true });
    defer a.free(img);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const mdir = try std.fmt.allocPrint(arena.allocator(), "{s}/{s}", .{ root, dir_name });
    var diag: Diag = .{};
    var m = exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag) catch |e| {
        std.debug.print("refused: {s}\n", .{diag.message()});
        return e;
    };
    defer m.deinit();
    // The MTP layer's K3 and K4 bank layers (experts even and odd, 4 minis each) as the bank's one routed layer.
    try testing.expectEqual(@as(usize, 2), m.layers.len);
    try testing.expectEqual(@as(u32, c.n_layers), m.layers[0].model_layer);
    try testing.expectEqual(@as(u32, 3), m.layers[0].k);
    try testing.expectEqual(@as(u32, 32), m.layers[1].minis * m.layers[1].n_held);
    try testing.expectEqual(@as(u32, 1), m.streamLayer(0, 7));
    try testing.expectEqual(@as(u16, 3), m.local[m.n_experts + 7]);
    try testing.expectEqual(@as(u64, 16), m.mini_inter);
    try testing.expectEqual(@as(u64, img.len), m.sidecar.size);
    // A wrong codebook multiplier, a short sidecar, a config of other dims.
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true, .multiplier = 0x83DCD12D }));
    try testing.expectError(error.QuantNotImplemented, exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "multiplier") != null);
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true, .truncate_file = true }));
    try testing.expectError(error.SidecarGeometry, exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), bank_file) != null);
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true }));
    var other = c;
    other.hidden_size = 256;
    try testing.expectError(error.DimsMismatch, exl3.Bank.openMtp(a, testing.io, mdir, &other, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "dims") != null);
    // The trunk's manifest is not the MTP directory's: its first bank layers are the routed layers'.
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{}));
    var sub = try tmp.dir.openDir(testing.io, dir_name, .{});
    defer sub.close(testing.io);
    try sub.writeFile(testing.io, .{ .sub_path = exl3.mtp_manifest_file, .data = try tmp.dir.readFileAlloc(testing.io, exl3.manifest_file, arena.allocator(), .limited(1 << 20)) });
    try testing.expectError(error.LayerGeometry, exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag));
    try testing.expect(std.mem.indexOf(u8, diag.message(), "bank layer entry 0") != null);
    // A uniform pack's MTP directory: one K3 bank layer of all 16 experts, the second stream layer empty.
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true, .k3_experts = c.n_routed_experts }));
    var m1 = try exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag);
    defer m1.deinit();
    try testing.expectEqual(@as(usize, 2), m1.layers.len);
    try testing.expectEqual(@as(u32, 64), m1.layers[0].minis * m1.layers[0].n_held);
    try testing.expectEqual(@as(u32, 0), m1.layers[1].n_held);
    try testing.expectEqual(@as(u32, 0), m1.streamLayer(0, 7));
    try testing.expectEqual(@as(u16, 7), m1.local[7]);
    // Two ranks: the same experts in minis of twice the width.
    a.free(try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true, .tp = 2 }));
    var m2 = try exl3.Bank.openMtp(a, testing.io, mdir, &c, &diag);
    defer m2.deinit();
    try testing.expectEqual(@as(u32, 16), m2.layers[0].minis * m2.layers[0].n_held);
    try testing.expectEqual(@as(u64, 32), m2.mini_inter);
}

test "glm mtp: the EXL3 bank's arrays are the records' segments byte for byte, [minis, ...], and each expert's first slot is its bank offset + local x tp" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    var c = try glm.Config.parse(a, try tinyText(), null, null);
    defer c.deinit(a);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [512]u8 = undefined;
    const root = try exl3.tmpRoot(&tmp, &rbuf);
    const img = try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true });
    defer a.free(img);
    var w = sdk.Weights.init(a);
    defer w.deinit();
    var b = try Exl3.open(a, testing.io, root, &c, &w, null);
    defer b.deinit();
    try testing.expectEqual(@as(usize, 2), b.n_banks);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var m = try exl3.Bank.openMtp(a, testing.io, try std.fmt.allocPrint(arena.allocator(), "{s}/{s}", .{ root, dir_name }), &c, null);
    defer m.deinit();
    for (m.layers, 0..) |l, bi| {
        const n_minis = l.minis * l.n_held;
        const bank = b.banks[bi];
        const arrs = [9]mlx.mlx_array{ bank.gate.trellis, bank.gate.svh, bank.gate.suh, bank.up.trellis, bank.up.svh, bank.up.suh, bank.down.trellis, bank.down.svh, bank.down.suh };
        for (l.segments, arrs, 0..) |sg, arr, ci| {
            try mlx.check(mlx.mlx_array_eval(arr));
            try testing.expectEqual(if (ci % 3 == 0) mlx.mlx_dtype.uint16 else mlx.mlx_dtype.float16, mlx.mlx_array_dtype(arr));
            try testing.expectEqual(@as(usize, n_minis) * sg.length, (mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr)));
            const bytes = mlx.mlx_array_data_uint8(arr).?[0..(mlx.mlx_array_size(arr) * mlx.mlx_array_itemsize(arr))];
            for (0..n_minis) |mi| {
                const off = l.base_offset + mi * l.record_bytes + sg.offset;
                try testing.expectEqualSlices(u8, img[off..][0..sg.length], bytes[mi * sg.length ..][0..sg.length]);
            }
        }
    }
    try mlx.check(mlx.mlx_array_eval(b.base));
    const base = mlx.mlx_array_data_int32(b.base).?;
    for (0..c.n_routed_experts) |e| try testing.expectEqual(@as(i32, @intCast(if (e % 2 == 0) (e / 2) * 4 else 32 + (e / 2) * 4)), base[e]);
}

test "glm mtp: the EXL3 bank's MoE on the GPU equals sushi's host decode of the same records (each routed expert = its 4 minis at its score)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = testing.allocator;
    // hidden 128 and minis of 128 (inter 512 over 4 ranks): the kernels' Hadamard blocks.
    const base_text = try tinyText();
    const text = try std.mem.replaceOwned(u8, a, base_text, "\"moe_intermediate_size\":64,", "\"moe_intermediate_size\":512,");
    defer a.free(text);
    var c = try glm.Config.parse(a, text, null, null);
    defer c.deinit(a);
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var rbuf: [512]u8 = undefined;
    const root = try exl3.tmpRoot(&tmp, &rbuf);
    const img = try exl3.writeSynth(a, testing.io, tmp.dir, &c, .{ .mtp_only = true, .signs = true });
    defer a.free(img);
    var w = sdk.Weights.init(a);
    defer w.deinit();
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s)) return error.SkipZigTest;
    var g = try G.init(a, s);
    defer g.deinit();
    var b = try Exl3.open(a, testing.io, root, &c, &w, null);
    defer b.deinit();
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    var m = try exl3.Bank.openMtp(a, testing.io, try std.fmt.allocPrint(arena.allocator(), "{s}/{s}", .{ root, dir_name }), &c, null);
    defer m.deinit();
    const h = c.hidden_size;
    const n = 2;
    const k = 8;
    var rng = std.Random.DefaultPrng.init(5);
    var xs: [n * 128]f32 = undefined;
    for (&xs) |*v| v.* = rng.random().floatNorm(f32) * 0.5;
    const ids = [n * k]i32{ 0, 3, 5, 6, 9, 10, 12, 15, 1, 2, 4, 7, 8, 11, 13, 14 };
    var sc: [n * k]f32 = undefined;
    for (&sc) |*v| v.* = 0.05 + rng.random().float(f32) * 0.2;
    const xb = try g.astype(try g.hostArray(std.mem.sliceAsBytes(&xs), &.{ n, @intCast(h) }, .float32), .bfloat16);
    var xin: [n * 128]f32 = undefined;
    _ = try g.hostF32(try g.astype(xb, .float32), &xin);
    const y = try b.moe(&g, xb, try g.hostArray(std.mem.sliceAsBytes(&ids), &.{ n, k }, .int32), try g.hostArray(std.mem.sliceAsBytes(&sc), &.{ n, k }, .float32));
    var got: [n * 128]f32 = undefined;
    _ = try g.hostF32(try g.astype(y, .float32), &got);
    // The host reference: sushi's own decode of each mini's three projections from the records (the EXL3 quant's).
    var ids16: [n * k]u16 = undefined;
    for (&ids16, ids) |*d, e| d.* = @intCast(e);
    var want: [n * 128]f32 = undefined;
    @import("exl3_quant.zig").hostMoe(img, &m, 0, &xin, &ids16, &sc, k, &want);
    var scale: f32 = 0;
    var worst: f32 = 0;
    for (want, got) |x, y_| {
        scale = @max(scale, @abs(x));
        worst = @max(worst, @abs(x - y_));
    }
    std.debug.print("glm mtp exl3: GPU MoE against the host decode, max |delta| {d:.5} at outputs up to {d:.3}\n", .{ worst, scale });
    try testing.expect(scale > 0.1);
    try testing.expect(worst <= 0.03 * scale);
}
