//! GLM-5.3's routed experts over the expert stream. Per routed-layer call the trunk hands the driver the MoE input
//! `x [n, hidden]`, the router's top-k `indices [n, k]` (int32) and their weights `scores [n, k]` (f32, normalized and
//! scaled), and gets back the weighted sum `[n, hidden]` in x's dtype (the reference's `(y * scores[..., None]).sum(-2)`).
//! The bank module `Bk` (its stream, its slot arrays) and the routed-expert math `M` (the C2 quant contract:
//! `gateUp`, `down`, `prefill`, `finishPrefill`) are comptime parameters: the affine bank binds MLX's `gather_qmm`
//! (`sdk_ext.quant.FromGatherMatmul(GatherQmm)`), another bank binds its own quant with no change here or in the trunk.
//!
//! A call of at most `max_route_ids` routed ids (decode, short prompts) is the decode lane: the routing barrier (the ids
//! and, with the lookahead, the next routed layer's scores read on the host), the route, the residents' wave at once,
//! then each miss part's gate/up after its gate/up bytes landed and its down after the rest (or every wave at once over
//! event-gate aliases), the release; the outputs joined in routed order. A wider call is the wide lane, per bank layer:
//! its residency seeded from the call's ids, the call's experts in groups of `max_route_ids` (its residents first, then
//! the misses read at the layer's start (`stageMisses`), then the rest, each hottest first) routed up to `wide_depth`
//! ahead, each group's rows per bank through the math's `prefill` in slices, committed as built and drained (while the
//! host builds the next) before the group's slots go back; then the combine (on the GPU one launch over the groups' outputs, else the join and the op chain in token slices).

const std = @import("std");
const env = @import("mlx_host").env;
const host_caps = @import("rt/streamed/host_caps.zig");
const gather_nax = if (host_caps.gather_nax) @import("mlx_host").gather_qmm_nax else struct {};
const builtin = @import("builtin");
const mlx = @import("sdk").mlx;
const sdk_ext = @import("rt/streamed/sdk_ext.zig");
const expert_policy = sdk_ext.expert.policy;
const expert_event = sdk_ext.expert.event;
const expert_stream = @import("rt/streamed/expert/stream.zig");
const ops = @import("rt/streamed/ops.zig");
const trunk = @import("trunk_kernels.zig");
const glm = @import("glm_moe_dsa.zig");
/// PROFILE builds (`-Dplugin-profile=true`): each decode-lane call's host stamps on the verify's GPU timeline.
const timeline = @import("rt/streamed/profile/verify_timeline.zig");
const pt = @import("prefill_timers.zig");

/// The parts one combine launch reads (`trunk_kernels.max_combine_parts`: Metal binds at most 31 buffers).
const max_combine_parts = trunk.max_combine_parts;

/// `(y * scores[..., None]).sum(-2)` of the routed rows in `parts` (at most `max_combine_parts`; token t's j-th routed
/// row is row `loc[t * k + j] & 0xFFFFFF` of part `loc[t * k + j] >> 24`, u32 `[n * k]`) as one launch of the trunk
/// registry's combine (`glm_moe_dsa_combine`: one thread per token and 4 hidden values, the token's `k` routed rows in
/// routed order, weighted and summed in f32, products and sums rounded apart, cast to `dt`): the op chain's bits.
fn combineOnGpu(bound: *const trunk.Bound, g: *ops.MlxOps, parts: []const ops.MlxOps.T, loc: ops.MlxOps.T, scores: ops.MlxOps.T, n: u32, k: u32, hidden: c_int, dt: ops.Dtype) !ops.MlxOps.T {
    std.debug.assert(parts.len > 0 and parts.len <= max_combine_parts and @rem(hidden, 4) == 0);
    // The slots past the parts hold the first part (never read).
    var inputs: [trunk.max_inputs]mlx.mlx_array = undefined;
    for (inputs[0..max_combine_parts], 0..) |*in, i| in.* = if (i < parts.len) parts[i] else parts[0];
    inputs[max_combine_parts] = loc;
    inputs[max_combine_parts + 1] = scores;
    const cfg = trunk.combineLaunch(n, k, @intCast(hidden), dt);
    var outs: [1]mlx.mlx_array = undefined;
    try bound.apply(.glm_moe_dsa_combine, &inputs, &cfg, &outs);
    return g.adopt(outs[0]);
}

/// The resident fused decode route (`Experts.fusedRow`): `glm_moe_dsa_dec_up` (or split-SG `dec_up_em` +
/// expert-major `dec_down_mr` + L2 `dec_comb` with optional fused residual `res` when `expert_major`), bit-identical to the stock route.
fn fusedOnGpu(bound: *const trunk.Bound, g: *ops.MlxOps, x: ops.MlxOps.T, indices: ops.MlxOps.T, map: ops.MlxOps.T, scores: ops.MlxOps.T, bank: anytype, shared: anytype, expert_major: bool, res: ?ops.MlxOps.T) !ops.MlxOps.T {
    const k: u32 = @intCast(g.shapeOf(indices).dim(1));
    const hidden: u32 = @intCast(g.shapeOf(x).dim(1));
    const inter: u32 = @intCast(g.shapeOf(bank.gate.w).dim(1));
    const dt = g.dtypeOf(x);
    var outs: [1]mlx.mlx_array = undefined;
    const up_in = [_]mlx.mlx_array{ x, indices, map, bank.gate.w, bank.gate.scales.?, bank.gate.biases.?, bank.up.w, bank.up.scales.?, bank.up.biases.?, shared.gate.w, shared.gate.s, shared.gate.b, shared.up.w, shared.up.s, shared.up.b };
    const up_cfg = if (expert_major) trunk.decUpEmLaunch(k, hidden, inter, dt) else trunk.decUpLaunch(k, hidden, inter, dt);
    try bound.apply(if (expert_major) .glm_moe_dsa_dec_up_em else .glm_moe_dsa_dec_up, &up_in, &up_cfg, &outs);
    const h = try g.adopt(outs[0]);
    if (expert_major) {
        const pv = [8]i32{ 1, if (res != null) 1 else 0, 0, 0, 0, 0, 0, 0 };
        const pa = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
        const down_in = [_]mlx.mlx_array{ h, indices, map, bank.down.w, bank.down.scales.?, bank.down.biases.?, shared.down.w, shared.down.s, shared.down.b, pa };
        const down_cfg = trunk.decDownMrLaunch(1, k, hidden, inter, dt);
        try bound.apply(.glm_moe_dsa_dec_down_mr, &down_in, &down_cfg, &outs);
        const part = try g.adopt(outs[0]);
        const comb_in = [_]mlx.mlx_array{ part, scores, res orelse x, pa };
        const comb_cfg = trunk.decCombLaunch(1, k, hidden, inter, dt);
        try bound.apply(.glm_moe_dsa_dec_comb, &comb_in, &comb_cfg, &outs);
        return g.adopt(outs[0]);
    }
    const down_in = [_]mlx.mlx_array{ h, indices, map, scores, bank.down.w, bank.down.scales.?, bank.down.biases.?, shared.down.w, shared.down.s, shared.down.b };
    const down_cfg = trunk.decDownLaunch(k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_dec_down, &down_in, &down_cfg, &outs);
    const out = try g.adopt(outs[0]);
    return if (res) |r| g.add(r, out) else out;
}

/// Multi-row deduplicated resident fused MoE (`R = 2..8`): split-SG expert-major `dec_up_mr` + expert-major
/// `dec_down_mr` into L2 + exact L2 `dec_comb` (with optional fused residual `res` add), reading each colliding routed
/// expert and the shared expert ONCE across rows, 100% bit-exact.
fn fusedMrOnGpu(bound: *const trunk.Bound, g: *ops.MlxOps, x: ops.MlxOps.T, indices: ops.MlxOps.T, map: ops.MlxOps.T, scores: ops.MlxOps.T, bank: anytype, shared: anytype, res: ?ops.MlxOps.T) !ops.MlxOps.T {
    const rows: u32 = @intCast(g.shapeOf(x).dim(0));
    const k: u32 = @intCast(g.shapeOf(indices).dim(1));
    const hidden: u32 = @intCast(g.shapeOf(x).dim(1));
    const inter: u32 = @intCast(g.shapeOf(bank.gate.w).dim(1));
    const dt = g.dtypeOf(x);
    const pv = [8]i32{ @intCast(rows), if (res != null) 1 else 0, 0, 0, 0, 0, 0, 0 };
    const pa = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
    var outs: [1]mlx.mlx_array = undefined;
    const up_in = [_]mlx.mlx_array{ x, indices, map, bank.gate.w, bank.gate.scales.?, bank.gate.biases.?, bank.up.w, bank.up.scales.?, bank.up.biases.?, shared.gate.w, shared.gate.s, shared.gate.b, shared.up.w, shared.up.s, shared.up.b, pa };
    const up_cfg = trunk.decUpMrLaunch(rows, k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_dec_up_mr, &up_in, &up_cfg, &outs);
    const h = try g.adopt(outs[0]);
    const down_in = [_]mlx.mlx_array{ h, indices, map, bank.down.w, bank.down.scales.?, bank.down.biases.?, shared.down.w, shared.down.s, shared.down.b, pa };
    const down_cfg = trunk.decDownMrLaunch(rows, k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_dec_down_mr, &down_in, &down_cfg, &outs);
    const part = try g.adopt(outs[0]);
    const comb_in = [_]mlx.mlx_array{ part, scores, res orelse x, pa };
    const comb_cfg = trunk.decCombLaunch(rows, k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_dec_comb, &comb_in, &comb_cfg, &outs);
    return g.adopt(outs[0]);
}

/// Zero-sync GPU-resident prompt MoE (`callResidentWideRes`): maps expert IDs -> base-bank slots on GPU, sorts
/// once via `argsort` + `glm_moe_dsa_moe_prep`, runs sorted `gather_qmm` (zero-copy `lhs=row_map` via upstream MLX
/// when `use_nax=false`, or `gather_qmm_nax` fused SwiGLU when `use_nax=true`), and fuses weighted combine +
/// `shared` + `res` in one launch (`glm_moe_dsa_prefill_combine`).
fn residentWideOnGpu(bound: *const trunk.Bound, g: *ops.MlxOps, x: ops.MlxOps.T, indices: ops.MlxOps.T, map: ops.MlxOps.T, scores: ops.MlxOps.T, bank: anytype, shared: ops.MlxOps.T, res: ops.MlxOps.T, use_nax: bool) !ops.MlxOps.T {
    const n: u32 = @intCast(g.shapeOf(x).dim(0));
    const k: u32 = @intCast(g.shapeOf(indices).dim(1));
    const m: u32 = n * k;
    const hidden: u32 = @intCast(g.shapeOf(x).dim(1));
    const inter: u32 = @intCast(g.shapeOf(bank.gate.w).dim(1));
    const dt = g.dtypeOf(x);
    const flat_ids = try g.reshape(indices, &.{@intCast(m)});
    const slots = try g.take(map, flat_ids, 0);
    const order = try g.argsort(slots, 0);
    const pv = [8]i32{ @intCast(m), 0, 0, 0, 0, 0, 0, 0 };
    const pa = try g.hostArray(std.mem.sliceAsBytes(&pv), &.{8}, .int32);
    var prep_outs: [3]mlx.mlx_array = undefined;
    const prep_cfg = trunk.moePrepLaunch(m, k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_moe_prep, &.{ order, slots, pa }, &prep_cfg, &prep_outs);
    const rhs = try g.adopt(prep_outs[0]);
    const row_map = try g.adopt(prep_outs[1]);
    const inv = try g.adopt(prep_outs[2]);
    const x3 = try g.reshape(x, &.{ @intCast(n), 1, @intCast(hidden) });
    var h3: ?ops.MlxOps.T = null;
    if (comptime host_caps.gather_nax) {
        if (use_nax and gather_nax.naxAvailable()) {
            const sigtab = try gather_nax.sigmoidTable(g.s);
            if (try gather_nax.sortedGateUp(
                x3,
                row_map,
                bank.gate.w,
                bank.gate.scales.?,
                bank.gate.biases.?,
                bank.up.w,
                bank.up.scales.?,
                bank.up.biases.?,
                rhs,
                sigtab,
                0,
                4,
                glm.group_size,
                false,
                true,
                g.s,
            )) |h_raw| {
                h3 = try g.adopt(h_raw);
            }
        }
    }
    const h_sorted: ops.MlxOps.T = h3 orelse blk: {
        const x_rep = try g.take(x3, row_map, 0);
        const gg = try g.gatherMatmul(x_rep, bank.gate.w, bank.gate.scales, bank.gate.biases, rhs, 4, glm.group_size, .affine, true);
        const uu = try g.gatherMatmul(x_rep, bank.up.w, bank.up.scales, bank.up.biases, rhs, 4, glm.group_size, .affine, true);
        break :blk try g.mul(try g.silu(gg), uu);
    };
    var y3: ?ops.MlxOps.T = null;
    if (comptime host_caps.gather_nax) {
        if (use_nax and gather_nax.naxAvailable()) {
            if (try gather_nax.sortedGather(
                h_sorted,
                bank.down.w,
                bank.down.scales.?,
                bank.down.biases.?,
                rhs,
                4,
                glm.group_size,
                false,
                true,
                g.s,
            )) |y_raw| {
                y3 = try g.adopt(y_raw);
            }
        }
    }
    const y_sorted: ops.MlxOps.T = y3 orelse try g.gatherMatmul(h_sorted, bank.down.w, bank.down.scales, bank.down.biases, rhs, 4, glm.group_size, .affine, true);
    const y2 = try g.reshape(y_sorted, &.{ @intCast(m), @intCast(hidden) });
    var comb_out: [1]mlx.mlx_array = undefined;
    const comb_cfg = trunk.prefillCombineLaunch(n, k, hidden, inter, dt);
    try bound.apply(.glm_moe_dsa_prefill_combine, &.{ y2, inv, scores, shared, res }, &comb_cfg, &comb_out);
    return g.adopt(comb_out[0]);
}

pub const BankKind = sdk_ext.expert.BankKind;
pub const SlotRef = sdk_ext.expert.SlotRef;
pub const max_route_ids = expert_policy.max_route_ids;
const n_banks = std.meta.fieldNames(BankKind).len;

/// The driver's construction-time routes.
/// The decode lane's host time per call, summed: blocked in the routing barrier (the GPU up to the router, with event
/// gates also its wait on the previous layer's bytes), the routes (the ids read, the plans, the reads submitted, the
/// lookahead's step), the waves' encode and commit.
/// `joined`: the calls whose outputs were more parts than the GPU combine reads (`max_combine_parts`), joined first.
/// `fused`: the calls the resident fused route served (no barrier, no route: none of the times above).
pub const HostSplit = struct { calls: u64 = 0, barrier_ns: u64 = 0, route_ns: u64 = 0, wave_ns: u64 = 0, joined: u64 = 0, fused: u64 = 0 };

pub const Options = struct {
    /// The waves wait on the reads' event gates (the stream built with `event`); off: the host waits.
    gated: bool = false,
    /// The routed combine on the trunk set's kernel (`combineOnGpu`): the construction's route on a GPU stream at an
    /// instantiation the registry serves (the module's trunk set, its compile check run there); null: the op chain's
    /// join and combine.
    combine: ?*const trunk.Bound = null,
    /// The MLX event the stream signals (gated MLX backends).
    event: ?expert_event.Event = null,
    /// The wide lane's groups in flight (at most the stream's `wide_depth`).
    wide_depth: u8 = 1,
    /// The resident fused decode route (`Experts.fused`) on the trunk set's kernels, which the module built and ran at
    /// the model's instantiation: a 4-bit affine bank at group 64 the gather quant binds; null: not installed.
    fused: ?*const trunk.Bound = null,
    /// The fused route on its expert-major kernels (`trunk.fused_em_kernels`, the module's `decode_expert_major`).
    expert_major: bool = false,
    /// Zero-sync GPU-resident prompt MoE kernels (`trunk.prefill_moe_kernels`: `moe_prep`, `prefill_combine`); null: off.
    prefill_moe: ?*const trunk.Bound = null,
    /// Use custom NAX fused SwiGLU / down kernels inside `residentWideOnGpu` (default false: upstream MLX sorted `gather_qmm`).
    nax_moe: bool = false,
};

pub fn Experts(comptime G: type, comptime Bk: type, comptime M: type) type {
    comptime sdk_ext.expert.assertBank(Bk);
    return struct {
        const Self = @This();
        const T = G.T;
        const S = Bk.Stream;
        pub const Stream = S.Stream;
        pub const Arrays = Bk.BankArrays;
        /// Stream layers per routed layer (GLM-5.3's EXL3 bank: its K3 and K4 bank layers): a call's ids split by the
        /// bank layer that holds each expert, one route each.
        pub const bpl: u32 = if (@hasDecl(Bk, "banks_per_layer")) Bk.banks_per_layer else 1;
        /// The quant fuses gate, up and down (`M.fused`): each wave runs once all its segments landed.
        const fused = @hasDecl(M, "fused_waves") and M.fused_waves;
        /// The resident fused decode route reads the gather quant's slot arrays of one bank layer per routed layer.
        const resident_fusable = G == ops.MlxOps and bpl == 1 and Arrays == sdk_ext.quant.BankArrays(sdk_ext.quant.GatherQmm.Arrays(G.T));
        comptime {
            if (bpl > 1 and !fused) @compileError("a bank of several bank layers per routed layer streams through a fused quant");
        }

        a: std.mem.Allocator,
        stream: *Stream,
        math: *M,
        hidden: c_int,
        n_experts: u32,
        /// Per routed layer, per bank kind: what the math binds (null: no rows, or released).
        banks: [][n_banks]?Arrays,
        opt: Options,
        transient_released: bool = false,
        wide: Wide = .{},
        staged: Staged = .{},
        /// The decode lane's read bytes by the first row of the call that routes the expert (row i of `x`), summed over
        /// calls until the caller zeroes it: a draft round's verify attributes its reads to the rows it keeps or rejects.
        row_bytes: [max_route_ids]u64 = @splat(0),
        /// The decode lane's host time, summed over calls until the caller zeroes it (`HostSplit`).
        host: HostSplit = .{},
        /// The combine on the GPU (`Options.combine`, the trunk set's kernel); null: the op chain's combine.
        combine_kernel: ?*const trunk.Bound = null,
        /// The resident fused route's kernels (`Options.fused`) and, per routed layer, its resident map (u32
        /// [n_experts]: each expert's base row; kept): set at the phase change for each layer that holds every expert
        /// in a base row (`mapResidents`), null elsewhere and outside decode (`dropResidentMaps`).
        fused_kernel: ?*const trunk.Bound = null,
        prefill_moe_kernel: ?*const trunk.Bound = null,
        resident_map: []?T = &.{},
        /// Test builds only: each decode-lane call's GPU combine also built as the op chain's join and combine and
        /// compared bit for bit (`checked` the calls compared, `differed` those whose outputs differ). A served build has
        /// no field and no branch for it.
        combine_check: if (builtin.is_test) CombineCheck else void = if (builtin.is_test) .{} else {},

        const CombineCheck = struct { on: bool = false, checked: u32 = 0, differed: u32 = 0 };

        /// The routes of the prompt layer whose misses were read at its start (`stageMisses`): each route's bank layer and
        /// experts, in route order; null once the call took it.
        const Staged = struct {
            layer: ?u32 = null,
            routes: [expert_stream.max_wide_depth]?*S.Route = @splat(null),
            sls: [expert_stream.max_wide_depth]u32 = undefined,
            n_routes: usize = 0,
            experts: std.ArrayList(u16) = .empty,
            bounds: [expert_stream.max_wide_depth + 1]usize = undefined,
        };

        /// The wide lane's host scratch, reused across calls.
        const Wide = struct {
            ids: std.ArrayList(u16) = .empty,
            first: std.ArrayList(i32) = .empty,
            distinct: std.ArrayList(u16) = .empty,
            order: std.ArrayList(u16) = .empty,
            count: std.ArrayList(u32) = .empty,
            /// The call's routed rows by group (each group's in row order) and each group's first index there.
            by_group: std.ArrayList(u32) = .empty,
            group_at: std.ArrayList(u32) = .empty,
            /// The groups: their bounds in `order`, each expert's group, each group's route.
            bounds: std.ArrayList(u32) = .empty,
            egroup: std.ArrayList(u16) = .empty,
            groute: std.ArrayList(?*S.Route) = .empty,
            staged_mark: std.ArrayList(bool) = .empty,
            slot: std.ArrayList(u32) = .empty,
            act: std.ArrayList(u32) = .empty,
            pos: std.ArrayList(u32) = .empty,
            inv: std.ArrayList(u32) = .empty,
            kept: std.ArrayList(T) = .empty,
            side_ids: std.ArrayList(u16) = .empty,
            /// The call's GEMM slices in flight (indices into `kept`): the slice window (`glm.prompt_gemm_slices_in_flight`).
            window: SliceWindow = .{},

            fn deinit(w: *Wide, a: std.mem.Allocator, g: *G) void {
                for (w.kept.items) |x| g.release(x);
                inline for (.{ &w.ids, &w.first, &w.distinct, &w.order, &w.count, &w.by_group, &w.group_at, &w.bounds, &w.egroup, &w.groute, &w.staged_mark, &w.slot, &w.act, &w.pos, &w.inv, &w.kept, &w.side_ids }) |l| l.deinit(a);
            }
        };

        /// A routed call's GEMM slices in flight, at most `glm.prompt_gemm_slices_in_flight`: each slice is committed as
        /// it is built (`commit`), and before the next is built the oldest still in flight is waited for (`admit`), so
        /// its transients are back in MLX's cache. The bill charges exactly this (`bill.gemm_rows_in_flight_window`): the
        /// schedule bounds the slices' transients on any box, not the GPU's pace against the host's.
        const SliceWindow = struct {
            const cap: usize = glm.prompt_gemm_slices_in_flight;
            ring: [cap]usize = undefined,
            head: usize = 0,
            n: usize = 0,

            fn admit(sw: *SliceWindow, g: *G, kept: []const T) !void {
                if (sw.n < cap) return;
                try g.evalAll(&.{kept[sw.ring[sw.head]]});
                sw.head = (sw.head + 1) % cap;
                sw.n -= 1;
            }

            fn commit(sw: *SliceWindow, g: *G, kept: []const T, at: usize) !void {
                try g.asyncEval(&.{kept[at]});
                sw.ring[(sw.head + sw.n) % cap] = at;
                sw.n += 1;
            }
        };

        pub fn init(a: std.mem.Allocator, g: *G, stream: *Stream, math: *M, hidden: u32, opt: Options) !Self {
            if (opt.gated and !stream.gated) return error.GatedNeedsStreamEvent;
            if (opt.gated and G == ops.MlxOps and opt.event == null) return error.GatedNeedsEvent;
            if (opt.wide_depth < 1 or opt.wide_depth > stream.wide_depth) return error.WideDepthExceedsStream;
            const banks = try a.alloc([n_banks]?Arrays, stream.layers.len);
            errdefer a.free(banks);
            for (banks, 0..) |*b, l| {
                b.* = @splat(null);
                for ([_]BankKind{ .base, .transient }) |kind| b[@backingInt(kind)] = try bind(stream, @intCast(l), kind);
            }
            // The combine route: the trunk set's kernel the module built and checked at its construction, never in a request.
            const combine_kernel: ?*const trunk.Bound = if (comptime G == ops.MlxOps) opt.combine else null;
            if (combine_kernel != null) std.debug.assert(mlx.streamIsGpu(g.s) and hidden % 4 == 0);
            const fused_kernel: ?*const trunk.Bound = if (comptime resident_fusable) opt.fused else null;
            const prefill_moe_kernel: ?*const trunk.Bound = if (comptime resident_fusable) opt.prefill_moe else null;
            const maps = try a.alloc(?T, if (fused_kernel != null or prefill_moe_kernel != null) stream.layers.len else 0);
            @memset(maps, null);
            return .{ .a = a, .stream = stream, .math = math, .hidden = @intCast(hidden), .n_experts = stream.bank.n_experts, .banks = banks, .opt = opt, .combine_kernel = combine_kernel, .fused_kernel = fused_kernel, .prefill_moe_kernel = prefill_moe_kernel, .resident_map = maps };
        }

        pub fn deinit(self: *Self, g: *G) void {
            self.dropResidentMaps(g);
            self.a.free(self.resident_map);
            self.staged.experts.deinit(self.a);
            self.wide.deinit(self.a, g);
            self.a.free(self.banks);
            self.* = undefined;
        }

        /// A bank with rows must have arrays the math binds (MLX slot memory).
        fn bind(stream: *Stream, layer: u32, kind: BankKind) !?Arrays {
            const arrays = stream.bankArrays(layer, kind);
            if (arrays == null and rowsOf(stream, layer, kind) > 0) return error.SlotArraysUnbound;
            return arrays;
        }

        fn rowsOf(stream: *Stream, layer: u32, kind: BankKind) u32 {
            const ls = &stream.layers[layer];
            return switch (kind) {
                .base => ls.base.rows,
                .ext => if (ls.ext) |e| e.rows else 0,
                .transient => stream.transient.rows,
            };
        }

        /// The phase change's first free: every transient binding nulled, then the stream frees the scratch.
        pub fn releaseTransient(self: *Self) !u64 {
            for (self.banks) |*b| b[@backingInt(BankKind.transient)] = null;
            self.transient_released = true;
            return self.stream.releaseTransient();
        }

        /// The one phase change: the stream grows; the grown rows and decode's window 0 are bound.
        pub fn grow(self: *Self, decode_rows: []const u32) !void {
            try self.stream.grow(decode_rows);
            for (self.banks, 0..) |*b, l| {
                b[@backingInt(BankKind.ext)] = try bind(self.stream, @intCast(l), .ext);
                b[@backingInt(BankKind.transient)] = try bind(self.stream, @intCast(l), .transient);
            }
            self.transient_released = false;
        }

        /// The resident fused route's maps, after the phase change (`grow`): each routed layer whose every expert sits
        /// in a base row gets its map; a layer with an expert elsewhere (or not resident) keeps the stock route. In
        /// decode such a layer has no miss, so nothing moves under its map until the reverse change drops it.
        pub fn mapResidents(self: *Self, g: *G) !void {
            self.dropResidentMaps(g);
            if (self.resident_map.len == 0) return;
            const rows = try self.a.alloc(u32, self.n_experts);
            defer self.a.free(rows);
            layers: for (self.resident_map, 0..) |*map, l| {
                const policy = &self.stream.layers[l].policy;
                for (rows, 0..) |*row, e| {
                    const slot = policy.slotOf(@intCast(e)) orelse continue :layers;
                    const ref = self.stream.slotRef(@intCast(l), slot);
                    if (ref.bank != .base) continue :layers;
                    row.* = ref.row;
                }
                map.* = g.keep(try g.hostArray(std.mem.sliceAsBytes(rows), &.{@intCast(self.n_experts)}, .uint32));
            }
        }

        /// Before the reverse phase change (and at the end): no layer is on the fused route.
        pub fn dropResidentMaps(self: *Self, g: *G) void {
            for (self.resident_map) |*map| if (map.*) |x| {
                g.release(x);
                map.* = null;
            };
        }

        /// The routed layers on the resident fused route now.
        pub fn residentLayers(self: *const Self) u32 {
            var n: u32 = 0;
            for (self.resident_map) |map| n += @intFromBool(map != null);
            return n;
        }

        /// Whether every expert of routed layer `layer` is resident in a base-bank row (no misses possible, so
        /// `predictSeed` / `readAheadSeed` / `stageMisses` are no-ops and `callResidentWideRes` can run zero-sync).
        pub fn allResident(self: *const Self, layer: u32) bool {
            return layer < self.resident_map.len and self.resident_map[layer] != null;
        }

        /// Zero-sync GPU-resident prompt MoE + fused `shared` + `res` add (`prefill_moe_kernels` + `gather_qmm_nax`).
        /// Returns null when the layer is not fully base-resident or the route is unavailable, so caller uses `call`.
        pub fn callResidentWideRes(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, shared: T, res: T) !?T {
            if (comptime !resident_fusable) return null;
            const kern = self.prefill_moe_kernel orelse return null;
            if (layer >= self.resident_map.len) return null;
            const map = self.resident_map[layer] orelse return null;
            const bank = self.banks[layer][@backingInt(BankKind.base)] orelse return null;
            if (g.dtypeOf(x) != .bfloat16 or g.shapeOf(x).dim(0) < 1) return null;
            return try residentWideOnGpu(kern, g, x, indices, map, scores, bank, shared, res, self.opt.nax_moe);
        }

        /// One decode row's routed and shared experts on the resident fused route: `x` [1, hidden], `indices` [1, k]
        /// int32, `scores` [1, k] f32, `shared` the shared expert (`.gate` / `.up` / `.down`, each `.w` / `.s` / `.b` /
        /// `.bits`) -> routed + shared, [1, hidden] in x's dtype, in two launches (`glm_moe_dsa_dec_up`, `_down`) with
        /// the stock route's bits (the gathers, the activation, the combine, the shared expert, the add). The ids never
        /// reach the host: no routing barrier, no route. Null where the route does not serve the call (not installed,
        /// another width or dtype, a layer without its map): the caller takes `call`.
        pub fn fusedRow(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, shared: anytype) !?T {
            return self.fusedRowRes(g, layer, x, indices, scores, shared, null);
        }

        pub fn fusedRowRes(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, shared: anytype, res: ?T) !?T {
            if (comptime !resident_fusable) return null;
            const kern = self.fused_kernel orelse return null;
            const map = self.resident_map[layer] orelse return null;
            const bank = self.banks[layer][@backingInt(BankKind.base)] orelse return null;
            const dt = g.dtypeOf(x);
            if (g.shapeOf(x).dim(0) != 1 or dt != .bfloat16) return null;
            if (shared.gate.bits != 4 or shared.up.bits != 4 or shared.down.bits != 4) return null;
            const out = try fusedOnGpu(kern, g, x, indices, map, scores, bank, shared, self.opt.expert_major, res);
            self.host.fused += 1;
            return out;
        }

        /// Multi-row (`2..8` rows) resident fused MoE with expert deduplication: reads each colliding routed expert
        /// and the shared expert ONCE across all `R` rows, bit-identical to `fusedRow` per row.
        pub fn fusedRows(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, shared: anytype) !?T {
            return self.fusedRowsRes(g, layer, x, indices, scores, shared, null);
        }

        pub fn fusedRowsRes(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, shared: anytype, res: ?T) !?T {
            if (comptime !resident_fusable) return null;
            const kern = self.fused_kernel orelse return null;
            const map = self.resident_map[layer] orelse return null;
            const bank = self.banks[layer][@backingInt(BankKind.base)] orelse return null;
            const dt = g.dtypeOf(x);
            const rows: u32 = @intCast(g.shapeOf(x).dim(0));
            const k: u32 = @intCast(g.shapeOf(indices).dim(1));
            if (rows < 2 or rows > 16 or rows * k > 128 or dt != .bfloat16) return null;
            if (shared.gate.bits != 4 or shared.up.bits != 4 or shared.down.bits != 4) return null;
            const out = try fusedMrOnGpu(kern, g, x, indices, map, scores, bank, shared, res);
            self.host.fused += rows;
            return out;
        }

        /// The reverse phase change's free: the grown rows' and window 0's bindings nulled, then the stream frees them.
        pub fn shrink(self: *Self, prompt_rows: []const u32, residents: S.Residents) !u64 {
            for (self.banks) |*b| {
                b[@backingInt(BankKind.ext)] = null;
                b[@backingInt(BankKind.transient)] = null;
            }
            self.transient_released = true;
            return self.stream.shrink(prompt_rows, residents);
        }

        /// The reverse phase change's allocation: the prompt's scratch re-created and bound.
        pub fn regrowTransient(self: *Self) !u64 {
            const bytes = try self.stream.regrowTransient();
            for (self.banks, 0..) |*b, l| b[@backingInt(BankKind.transient)] = try bind(self.stream, @intCast(l), .transient);
            self.transient_released = false;
            return bytes;
        }

        /// After the forward's last eval: settles and unpins released calls.
        pub fn flush(self: *Self) !void {
            // The call's promotions landed before anything reads their rows (the next request, decode's grow).
            self.stream.settleCopies();
            try self.stream.flush();
        }

        /// The stream is in its prompt phase (before `grow`): a prompt call's predictor has rows to read ahead into. A
        /// multi-row step past the phase change (a decode-phase `extend`) predicts nothing.
        pub fn prompting(self: *const Self) bool {
            return self.stream.phase == .prefill;
        }

        /// P1: layer `layer`'s predicted experts (hottest first) read ahead of its routed call (prompt phase).
        pub fn readAheadSeed(self: *Self, layer: u32, experts: []const u16) !void {
            if (bpl == 1) return self.stream.readAheadSeed(layer, experts) else {
                // One read-ahead is live at a time: the first bank layer's share of the seed, hottest first.
                var buf: [512]u16 = undefined;
                var n: usize = 0;
                for (experts) |e| if (n < buf.len and self.stream.bank.streamLayer(layer, e) == bpl * layer) {
                    buf[n] = e;
                    n += 1;
                };
                return self.stream.readAheadSeed(bpl * layer, buf[0..n]);
            }
        }

        /// A wide prompt call's misses read at its layer's start, before its attention: each bank layer's non-resident
        /// experts (in expert order) routed into transient rows in groups, as many as all windows but two hold (the
        /// call's groups alternate in those two; a bank layer's residents are held meanwhile: no staged miss evicts one);
        /// `callWide` serves them from these routes. A call of at least 8 rows per expert routes nearly every expert, so
        /// nearly every staged read is used.
        pub fn stageMisses(self: *Self, layer: u32) !void {
            const st = &self.staged;
            std.debug.assert(st.layer == null);
            if (self.opt.wide_depth < 3) return;
            const max_routes: usize = self.opt.wide_depth - 2;
            const group_n = self.stream.max_route_ids;
            st.experts.clearRetainingCapacity();
            st.bounds[0] = 0;
            st.n_routes = 0;
            st.layer = layer;
            errdefer self.dropStaged();
            for (0..bpl) |side| {
                if (st.n_routes == max_routes) break;
                const sl = bpl * layer + @as(u32, @intCast(side));
                const policy = &self.stream.layers[sl].policy;
                const e0 = st.experts.items.len;
                for (0..self.n_experts) |e| {
                    const id: u16 = @intCast(e);
                    if (bpl > 1 and self.stream.bank.streamLayer(layer, id) != sl) continue;
                    if (policy.slotOf(id) == null) try st.experts.append(self.a, id);
                }
                if (st.experts.items.len == e0) continue;
                try self.stream.holdResidents(sl);
                defer self.stream.releaseHeld();
                var lo = e0;
                while (lo < st.experts.items.len and st.n_routes < max_routes) {
                    const hi = @min(lo + group_n, st.experts.items.len);
                    st.routes[st.n_routes] = try self.stream.route(sl, st.experts.items[lo..hi], &.{});
                    st.sls[st.n_routes] = sl;
                    st.n_routes += 1;
                    st.bounds[st.n_routes] = hi;
                    lo = hi;
                }
                st.experts.shrinkRetainingCapacity(lo);
            }
            if (st.n_routes == 0) st.layer = null;
        }

        /// Group `gi`'s waves (`outs`, committed) drained before its slots go back (the next route may refill them), its
        /// route released, the groups after it routed on stream layer `sl` while windows are free.
        fn drainGroup(self: *Self, g: *G, w: *Wide, sl: u32, gi: usize, outs: []const T, next: *usize, live: *usize, depth: usize, comptime ahead: anytype) !void {
            const td = pt.now();
            try g.evalAll(outs);
            pt.chargeRouted(.compute, td);
            const tr = pt.now();
            const r = w.groute.items[gi].?;
            var cand: Seeds = .{};
            seedsOf(&self.stream.layers[sl].policy, w.order.items[w.bounds.items[gi]..w.bounds.items[gi + 1]], r.plan.slotsOf(), &cand);
            self.stream.release(r);
            w.groute.items[gi] = null;
            live.* -= 1;
            if (cand.n > 0) {
                const tp = pt.now();
                // The eval above consumed the group: its route unpinned (its rows the policy's again), then its seed
                // experts' copies handed to the copier (a route into their window waits for them).
                try self.stream.flush();
                var items: [max_route_ids]S.Stream.Promotion = undefined;
                for (cand.items[0..cand.n], items[0..cand.n]) |cd, *it| it.* = .{ .e = cd.e, .from = cd.slot };
                _ = self.stream.promote(sl, items[0..cand.n]);
                pt.chargeRouted(.promote, tp);
            }
            try ahead(self, w, sl, next, live, depth);
            pt.chargeRouted(.route, tr);
        }

        /// A group's seed experts (the call's hottest, `LayerPolicy.seed`) that its route read into transient rows (a
        /// staged route, planned before the seed was known): each expert and its transient slot, hottest first.
        const Seeds = struct { items: [max_route_ids]struct { e: u16, slot: u32, n: u32 } = undefined, n: usize = 0 };

        fn seedsOf(pol: *const expert_policy.LayerPolicy, exps: []const u16, slots: []const u32, out: *Seeds) void {
            for (exps, slots) |e, slot| {
                if (slot < pol.capacity or !pol.seed.isSet(e)) continue;
                out.items[out.n] = .{ .e = e, .slot = slot, .n = pol.call_counts[e] };
                out.n += 1;
            }
            const C = @TypeOf(out.items[0]);
            std.sort.insertion(C, out.items[0..out.n], {}, struct {
                fn lt(_: void, x: C, y: C) bool {
                    return if (x.n != y.n) x.n > y.n else x.e < y.e;
                }
            }.lt);
        }

        /// The staged routes the call did not take released (its end, or an error between `stageMisses` and the call).
        pub fn dropStaged(self: *Self) void {
            const st = &self.staged;
            if (st.layer == null) return;
            for (st.routes[0..st.n_routes]) |*rt| if (rt.*) |r| {
                self.stream.release(r);
                rt.* = null;
            };
            st.layer = null;
            st.n_routes = 0;
        }

        /// One routed-layer call: x [n, hidden], indices [n, k] int32, scores [n, k] f32 -> the weighted sum [n, hidden]
        /// in x's dtype. `next_scores` [n, n_experts] f32: the next routed layer's routing scores on this call's rows (the
        /// decode lookahead's predictor), evaluated with the ids at the routing barrier; null for none. `hoist`: arrays
        /// that do not wait on this call (the shared expert), committed behind the hit wave once the reads are issued, so
        /// the GPU runs them during the read wait (the decode lane; the wide lane leaves them to the caller).
        pub fn call(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, next_scores: ?T, hoist: []const T) !T {
            const n: u32 = @intCast(g.shapeOf(x).dim(0));
            const k: u32 = @intCast(g.shapeOf(indices).dim(1));
            if (n * k > self.stream.max_route_ids) return self.callWide(g, layer, x, indices, scores, n, k);
            const acc = if (bpl > 1) try self.callDecodeSplit(g, layer, x, indices, next_scores, n, k, hoist) else try self.callDecode(g, layer, x, indices, next_scores, n, k, hoist);
            return self.joinCombine(g, &acc, scores, n, k, g.dtypeOf(x));
        }

        /// The decode lane's outputs `acc` (in wave order; `acc.pos` their routed positions) weighted by `scores` and
        /// summed per row, in `dt`: on the GPU, at most `max_combine_parts` outputs, the combine reads each routed row
        /// where its wave left it (`combineOnGpu`: the op chain's bits); else the rows joined in routed order and
        /// `combine`.
        fn joinCombine(self: *Self, g: *G, acc: *const Acc, scores: T, n: u32, k: u32, dt: ops.Dtype) !T {
            const n_ids = n * k;
            const outs = acc.outs[0..acc.n_outs];
            // The construction's route (`combine_kernel`), then the call's own value: the parts the kernel binds.
            if (comptime G == ops.MlxOps) if (self.combine_kernel) |kern| if (outs.len <= max_combine_parts) {
                var loc: [max_route_ids]u32 = undefined;
                var j: usize = 0;
                for (outs, 0..) |part, pi| for (0..@intCast(g.shapeOf(part).dim(0))) |row| {
                    loc[acc.pos[j]] = @as(u32, @intCast(pi)) << 24 | @as(u32, @intCast(row));
                    j += 1;
                };
                const lc = try g.hostArray(std.mem.sliceAsBytes(loc[0..n_ids]), &.{@intCast(n_ids)}, .uint32);
                const out = try combineOnGpu(kern, g, outs, lc, scores, n, k, self.hidden, dt);
                if (comptime builtin.is_test) if (self.combine_check.on) {
                    // f32 holds every bf16 bit (both zeros apart): the bits compared on the host.
                    const want = try combine(g, try self.joinRows(g, acc, n, k), scores, dt);
                    const len = n * @as(usize, @intCast(self.hidden));
                    const got_v = try self.a.alloc(f32, 2 * len);
                    defer self.a.free(got_v);
                    _ = try g.hostF32(try g.astype(out, .float32), got_v[0..len]);
                    _ = try g.hostF32(try g.astype(want, .float32), got_v[len..]);
                    self.combine_check.checked += 1;
                    if (!std.mem.eql(u8, std.mem.sliceAsBytes(got_v[0..len]), std.mem.sliceAsBytes(got_v[len..]))) self.combine_check.differed += 1;
                };
                return out;
            };
            self.host.joined += 1;
            return combine(g, try self.joinRows(g, acc, n, k), scores, dt);
        }

        /// `acc`'s rows in routed order, `[n, k, hidden]`.
        fn joinRows(self: *const Self, g: *G, acc: *const Acc, n: u32, k: u32) !T {
            const n_ids = n * k;
            const joined = try g.concat(acc.outs[0..acc.n_outs], 0);
            var order: [max_route_ids]u32 = undefined;
            for (acc.pos[0..acc.n_pos], 0..) |p, j| order[p] = @intCast(j);
            const ord = try g.hostArray(std.mem.sliceAsBytes(order[0..n_ids]), &.{@intCast(n_ids)}, .uint32);
            return g.reshape(try g.take(joined, ord, 0), &.{ @intCast(n), @intCast(k), self.hidden });
        }

        /// `(y * scores[..., None]).sum(-2)` in f32, cast to `dt` (the reference's combine).
        fn combine(g: *G, y: T, scores: T, dt: ops.Dtype) !T {
            const w = try g.expandDims(scores, -1);
            return g.astype(try g.sum(try g.mul(y, w), -2, false), dt);
        }

        const Group = struct { bank: BankKind, n: u32 = 0, pos: [max_route_ids]u8 = undefined };
        const Wave = struct {
            groups: [n_banks]Group = undefined,
            n: usize = 0,
            ids: [n_banks]T = undefined,
            h: [n_banks]T = undefined,
        };
        const Acc = struct {
            outs: [2 * max_route_ids]T = undefined,
            n_outs: usize = 0,
            pos: [max_route_ids]u32 = undefined,
            n_pos: usize = 0,
        };

        /// Wave `w`'s positions grouped by bank in first appearance, each group's gate/up and activation.
        fn gateUpWave(self: *Self, g: *G, layer: u32, x: T, k: u32, sv: sdk_ext.expert.Served, w: u8, over: ?*const [n_banks]?Arrays) !Wave {
            var wave: Wave = .{};
            for (sv.waves, sv.refs, 0..) |wv, ref, pos| {
                if (wv != w) continue;
                const gi = for (wave.groups[0..wave.n], 0..) |gr, i| {
                    if (gr.bank == ref.bank) break i;
                } else blk: {
                    wave.groups[wave.n] = .{ .bank = ref.bank };
                    wave.n += 1;
                    break :blk wave.n - 1;
                };
                const gr = &wave.groups[gi];
                gr.pos[gr.n] = @intCast(pos);
                gr.n += 1;
            }
            for (wave.groups[0..wave.n], 0..) |*gr, i| {
                const arrays = (if (over) |o| o[@backingInt(gr.bank)] else self.banks[layer][@backingInt(gr.bank)]) orelse return error.SlotArraysUnbound;
                var tok: [max_route_ids]i32 = undefined;
                var rows: [max_route_ids]u32 = undefined;
                for (gr.pos[0..gr.n], tok[0..gr.n], rows[0..gr.n]) |pos, *t, *r| {
                    t.* = @intCast(pos / k);
                    r.* = sv.refs[pos].row;
                }
                const nn: c_int = @intCast(gr.n);
                const xs = try g.take(x, try g.hostArray(std.mem.sliceAsBytes(tok[0..gr.n]), &.{nn}, .int32), 0);
                wave.ids[i] = try g.hostArray(std.mem.sliceAsBytes(rows[0..gr.n]), &.{nn}, .uint32);
                wave.h[i] = try self.math.gateUp(g, xs, wave.ids[i], arrays.gate, arrays.up);
            }
            return wave;
        }

        fn downWave(self: *Self, g: *G, layer: u32, wave: *const Wave, acc: *Acc, over: ?*const [n_banks]?Arrays) ![]const T {
            const first = acc.n_outs;
            for (wave.groups[0..wave.n], 0..) |*gr, i| {
                const arrays = (if (over) |o| o[@backingInt(gr.bank)] else self.banks[layer][@backingInt(gr.bank)]) orelse return error.SlotArraysUnbound;
                acc.outs[acc.n_outs] = try self.math.down(g, wave.h[i], wave.ids[i], arrays.down);
                acc.n_outs += 1;
                for (gr.pos[0..gr.n]) |pos| {
                    acc.pos[acc.n_pos] = pos;
                    acc.n_pos += 1;
                }
            }
            return acc.outs[first..acc.n_outs];
        }

        /// The event-wait aliases of every array of the projections in `ps` (a struct of projections, or of optional
        /// ones), read by the GPU after `value` and `deps`: one wait per array (`waitArrays`).
        fn waitAll(self: *Self, g: *G, ps: anytype, value: u64, deps: []const T) !@TypeOf(ps) {
            const P = @TypeOf(ps);
            var out = ps;
            inline for (comptime std.meta.fieldNames(P)) |pf| {
                const p = @field(ps, pf);
                if (@typeInfo(@TypeOf(p)) == .optional) {
                    if (p) |q| @field(out, pf) = try self.waitArrays(g, q, value, deps);
                } else @field(out, pf) = try self.waitArrays(g, p, value, deps);
            }
            return out;
        }

        /// An event wait's aliases of every array of one projection (`outs` fresh), read by the GPU after `value`.
        fn waitArrays(self: *Self, g: *G, p: anytype, value: u64, deps: []const T) !@TypeOf(p) {
            var out = p;
            inline for (comptime std.meta.fieldNames(@TypeOf(p))) |f| {
                const v = @field(p, f);
                const x: ?T = if (@TypeOf(v) == T) v else v;
                if (x) |arr| {
                    var o = [1]T{undefined};
                    if (G == ops.MlxOps) {
                        o[0] = mlx.mlx_array_new();
                        try expert_event.wait(&.{arr}, self.opt.event.?, value, deps, false, g.s, &o);
                        o[0] = try g.adopt(o[0]);
                    } else o[0] = try g.eventAlias(arr, value, deps.len);
                    @field(out, f) = o[0];
                }
            }
            return out;
        }

        /// The gated waves: every part's gate/up over bank arrays waited at `gu`, then part p's down over arrays
        /// waited at `down_first + p`, after every gate/up and the previous part's down. Nothing waits on the host.
        fn gatedParts(self: *Self, g: *G, layer: u32, x: T, k: u32, sv: sdk_ext.expert.Served, gates: sdk_ext.expert.Gates, acc: *Acc) !void {
            var gu: [n_banks]?Arrays = @splat(null);
            for (sv.waves, sv.refs) |w, ref| {
                const b = @backingInt(ref.bank);
                if (w == 0 or gu[b] != null) continue;
                const arrays = self.banks[layer][b] orelse return error.SlotArraysUnbound;
                const w2 = try self.waitAll(g, .{ .gate = arrays.gate, .up = arrays.up }, gates.gu, &.{});
                gu[b] = .{ .gate = w2.gate, .up = w2.up, .down = arrays.down };
            }
            var waves: [max_route_ids]Wave = undefined;
            var hs: [max_route_ids]T = undefined;
            var n_hs: usize = 0;
            for (0..sv.n_parts) |p| {
                waves[p] = try self.gateUpWave(g, layer, x, k, sv, @intCast(p + 1), &gu);
                for (waves[p].h[0..waves[p].n]) |h| {
                    hs[n_hs] = h;
                    n_hs += 1;
                }
            }
            var prev: []const T = &.{};
            for (0..sv.n_parts) |p| {
                var deps: [2 * max_route_ids]T = undefined;
                @memcpy(deps[0..n_hs], hs[0..n_hs]);
                @memcpy(deps[n_hs..][0..prev.len], prev);
                var dn = gu;
                const d0 = if (dn[0]) |arr| arr.down else null;
                const d1 = if (dn[1]) |arr| arr.down else null;
                const d2 = if (dn[2]) |arr| arr.down else null;
                const wd = try self.waitAll(g, .{ .b0 = d0, .b1 = d1, .b2 = d2 }, gates.down_first + p, deps[0 .. n_hs + prev.len]);
                if (dn[0]) |*arr| arr.down = wd.b0.?;
                if (dn[1]) |*arr| arr.down = wd.b1.?;
                if (dn[2]) |*arr| arr.down = wd.b2.?;
                prev = try self.downWave(g, layer, &waves[p], acc, &dn);
            }
        }

        /// The decode lane: the routed outputs in wave order and their routed positions (`Acc`).
        fn callDecode(self: *Self, g: *G, layer: u32, x: T, indices: T, next_scores: ?T, n: u32, k: u32, hoist: []const T) !Acc {
            const n_ids = n * k;
            const t0 = timeline.now();
            var id_buf: [max_route_ids]u16 = undefined;
            var score_buf: [sdk_ext.expert.lookahead.max_rows * 512]f32 = undefined;
            var sc: []const f32 = &.{};
            const read_next = next_scores != null and self.stream.route_lookahead and n * self.n_experts <= score_buf.len;
            if (read_next) {
                try g.evalAll(&.{ indices, next_scores.? });
                sc = try g.hostF32(next_scores.?, score_buf[0 .. n * self.n_experts]);
            }
            const ids = try g.hostIds(indices, id_buf[0..n_ids]);
            const t1 = timeline.now();
            const r = try self.stream.route(layer, ids, sc);
            const t2 = timeline.now();
            defer self.noteHost(t0, t1, t2);
            var released = false;
            errdefer if (!released) self.stream.release(r);
            const record = self.stream.bank.layers[layer].logical_bytes;
            for (r.plan.loadsOf(), r.reads[0..r.plan.n_loads]) |l, read| if (read) {
                const at = std.mem.indexOfScalar(u16, ids, l.expert) orelse continue;
                self.row_bytes[at / k] += record;
            };
            var refs: [max_route_ids]SlotRef = undefined;
            var waves: [max_route_ids]u8 = undefined;
            _ = self.stream.refsOf(r, &refs);
            var bufs: [max_route_ids][max_route_ids]expert_policy.Load = undefined;
            var parts: [max_route_ids][]const expert_policy.Load = undefined;
            for (0..r.n_parts) |p| parts[p] = r.partLoads(@intCast(p), &bufs[p]);
            expert_stream.wavesOf(&r.plan, r.hit_slots[0..r.plan.n_hits], parts[0..r.n_parts], waves[0..n_ids]);
            const sv: sdk_ext.expert.Served = .{ .refs = refs[0..n_ids], .waves = waves[0..n_ids], .n_parts = r.n_parts };
            var acc: Acc = .{};
            const hits = try self.gateUpWave(g, layer, x, k, sv, 0, null);
            // The hit wave and the hoisted arrays in one commit, ahead of every wait on a read.
            var early: [n_banks + 4]T = undefined;
            var n_early: usize = 0;
            if (hits.n > 0) for (try self.downWave(g, layer, &hits, &acc, null)) |o| {
                early[n_early] = o;
                n_early += 1;
            };
            for (hoist) |h| {
                if (n_early == early.len) break;
                early[n_early] = h;
                n_early += 1;
            }
            if (n_early > 0) try g.asyncEval(early[0..n_early]);
            if (self.opt.gated) {
                if (try self.stream.gate(r)) |gates| try self.gatedParts(g, layer, x, k, sv, gates, &acc);
            } else for (0..sv.n_parts) |p| {
                const part: u32 = @intCast(p);
                try self.stream.waitGu(r, part);
                const wave = try self.gateUpWave(g, layer, x, k, sv, @intCast(p + 1), null);
                try g.asyncEval(wave.h[0..wave.n]);
                try self.stream.waitDown(r, part);
                try g.asyncEval(try self.downWave(g, layer, &wave, &acc, null));
            }
            self.stream.release(r);
            released = true;
            return acc;
        }

        /// One route of a split call: its stream layer, its ids and their positions in the call (routed order), its
        /// slot refs and each position's wave.
        const Side = struct {
            sl: u32 = 0,
            n: u32 = 0,
            ids: [max_route_ids]u16 = undefined,
            pos: [max_route_ids]u8 = undefined,
            r: ?*S.Route = null,
            refs: [max_route_ids]SlotRef = undefined,
            waves: [max_route_ids]u8 = undefined,
        };

        /// The decode lane over a routed layer's `bpl` bank layers: the ids split by the bank layer that holds each
        /// expert and every route made before any wave (their reads in flight together; the last route settles the
        /// lookahead and reads ahead the next routed layer's experts over all its bank layers), every route's hit wave
        /// and the hoisted arrays in one commit, then each route's parts as fused waves, each once all its segments
        /// landed; the outputs in wave order and their routed positions (`Acc`).
        fn callDecodeSplit(self: *Self, g: *G, layer: u32, x: T, indices: T, next_scores: ?T, n: u32, k: u32, hoist: []const T) !Acc {
            const n_ids = n * k;
            const bank = self.stream.bank;
            const t0 = timeline.now();
            if (comptime timeline.enabled) timeline.point(layer, .call, self.readGauge(), false);
            var id_buf: [max_route_ids]u16 = undefined;
            var score_buf: [sdk_ext.expert.lookahead.max_rows * 512]f32 = undefined;
            var sc: []const f32 = &.{};
            const read_next = next_scores != null and self.stream.route_lookahead and n * self.n_experts <= score_buf.len;
            if (read_next) {
                try g.evalAll(&.{ indices, next_scores.? });
                sc = try g.hostF32(next_scores.?, score_buf[0 .. n * self.n_experts]);
            }
            const ids = try g.hostIds(indices, id_buf[0..n_ids]);
            const t1 = timeline.now();
            if (comptime timeline.enabled) timeline.point(layer, .barrier, 0, false);
            var sides: [bpl]Side = @splat(.{});
            for (&sides, 0..) |*sd, i| sd.sl = bpl * layer + @as(u32, @intCast(i));
            for (ids, 0..) |e, p| {
                const sd = &sides[bank.streamLayer(layer, e) - bpl * layer];
                sd.ids[sd.n] = e;
                sd.pos[sd.n] = @intCast(p);
                sd.n += 1;
            }
            errdefer for (&sides) |*sd| if (sd.r) |r| {
                self.stream.release(r);
                sd.r = null;
            };
            var last: usize = 0;
            for (sides, 0..) |sd, i| if (sd.n > 0) {
                last = i;
            };
            // The route recorder (a diagnostic): one route of the call, each bank layer's route flags its own ids.
            if (comptime sdk_ext.expert.stream.recording) if (self.stream.recorder) |rec| if (self.stream.phase == .decode) rec.call(layer, ids);
            defer if (comptime sdk_ext.expert.stream.recording) if (self.stream.recorder) |rec| rec.endCall();
            for (&sides, 0..) |*sd, i| {
                if (sd.n == 0) continue;
                const r = if (i == last) try self.stream.route(sd.sl, sd.ids[0..sd.n], sc) else try self.stream.routeHeld(sd.sl, sd.ids[0..sd.n]);
                sd.r = r;
                const geom = &bank.layers[sd.sl];
                const record = @as(u64, S.minisOf(geom)) * geom.logical_bytes;
                for (r.plan.loadsOf(), r.reads[0..r.plan.n_loads]) |l, read| if (read) {
                    const at = std.mem.indexOfScalar(u16, sd.ids[0..sd.n], l.expert) orelse continue;
                    self.row_bytes[sd.pos[at] / k] += record;
                };
                _ = self.stream.refsOf(r, &sd.refs);
                var bufs: [max_route_ids][max_route_ids]expert_policy.Load = undefined;
                var parts: [max_route_ids][]const expert_policy.Load = undefined;
                for (0..r.n_parts) |p| parts[p] = r.partLoads(@intCast(p), &bufs[p]);
                expert_stream.wavesOf(&r.plan, r.hit_slots[0..r.plan.n_hits], parts[0..r.n_parts], sd.waves[0..sd.n]);
            }
            if (comptime timeline.enabled) timeline.point(layer, .route, 0, false);
            const t2 = timeline.now();
            defer self.noteHost(t0, t1, t2);
            var acc: Acc = .{};
            // Every route's hit wave and the hoisted arrays in one commit, ahead of every wait on a read.
            var early: [bpl * n_banks + 4]T = undefined;
            var n_early: usize = 0;
            for (&sides) |*sd| if (sd.r != null) for (try self.fusedWave(g, sd, x, k, 0, &acc, null)) |o| {
                early[n_early] = o;
                n_early += 1;
            };
            for (hoist) |h| {
                if (n_early == early.len) break;
                early[n_early] = h;
                n_early += 1;
            }
            if (n_early > 0) try g.asyncEval(early[0..n_early]);
            if (comptime timeline.enabled) timeline.point(layer, .hit, 0, false);
            var prev: []const T = &.{};
            var missed = false;
            var gu_first: u64 = 0;
            for (&sides) |*sd| if (sd.r) |r| {
                missed = missed or r.n_parts > 0;
                if (self.opt.gated) {
                    const gates = (try self.stream.gate(r)) orelse continue;
                    if (gu_first == 0) gu_first = gates.gu;
                    // The layer's gate/up value is its first route's, its last down value its last route's.
                    if (comptime timeline.enabled) timeline.gate(layer, gu_first, gates.down_first, gates.n_parts);
                    for (0..r.n_parts) |p| {
                        // Part p's banks waited at its down gate: every gate/up of the route and its own down landed.
                        var over: [n_banks]?Arrays = @splat(null);
                        for (sd.waves[0..sd.n], sd.refs[0..sd.n]) |w, ref| {
                            const b = @backingInt(ref.bank);
                            if (w != p + 1 or over[b] != null) continue;
                            const arrays = self.banks[sd.sl][b] orelse return error.SlotArraysUnbound;
                            over[b] = try self.waitAll(g, arrays, gates.down_first + p, prev);
                        }
                        prev = try self.fusedWave(g, sd, x, k, @intCast(p + 1), &acc, &over);
                    }
                } else for (0..r.n_parts) |p| {
                    try self.stream.waitGu(r, @intCast(p));
                    try self.stream.waitDown(r, @intCast(p));
                    try g.asyncEval(try self.fusedWave(g, sd, x, k, @intCast(p + 1), &acc, null));
                }
            };
            if (comptime timeline.enabled) timeline.point(layer, .end, self.readGauge(), missed);
            for (&sides) |*sd| if (sd.r) |r| {
                self.stream.release(r);
                sd.r = null;
            };
            return acc;
        }

        /// Side `sd`'s positions in wave `w`, grouped by bank in first appearance: each group's rows of x through the
        /// quant's fused wave (over `over`'s waited arrays when given), their positions in the call recorded in `acc`.
        fn fusedWave(self: *Self, g: *G, sd: *const Side, x: T, k: u32, w: u8, acc: *Acc, over: ?*const [n_banks]?Arrays) ![]const T {
            const first = acc.n_outs;
            var groups: [n_banks]Group = undefined;
            var ng: usize = 0;
            for (sd.waves[0..sd.n], sd.refs[0..sd.n], 0..) |wv, ref, i| {
                if (wv != w) continue;
                const gi = for (groups[0..ng], 0..) |gr, j| {
                    if (gr.bank == ref.bank) break j;
                } else blk: {
                    groups[ng] = .{ .bank = ref.bank };
                    ng += 1;
                    break :blk ng - 1;
                };
                groups[gi].pos[groups[gi].n] = @intCast(i);
                groups[gi].n += 1;
            }
            for (groups[0..ng]) |*gr| {
                const arrays = (if (over) |o| o[@backingInt(gr.bank)] else self.banks[sd.sl][@backingInt(gr.bank)]) orelse return error.SlotArraysUnbound;
                var tok: [max_route_ids]i32 = undefined;
                var rows: [max_route_ids]u32 = undefined;
                for (gr.pos[0..gr.n], tok[0..gr.n], rows[0..gr.n]) |i, *t, *r| {
                    t.* = @intCast(sd.pos[i] / k);
                    r.* = sd.refs[i].row;
                }
                const nn: c_int = @intCast(gr.n);
                const xs = try g.take(x, try g.hostArray(std.mem.sliceAsBytes(tok[0..gr.n]), &.{nn}, .int32), 0);
                acc.outs[acc.n_outs] = try self.math.fused(g, xs, rows[0..gr.n], arrays);
                acc.n_outs += 1;
                for (gr.pos[0..gr.n]) |i| {
                    acc.pos[acc.n_pos] = sd.pos[i];
                    acc.n_pos += 1;
                }
            }
            return acc.outs[first..acc.n_outs];
        }

        /// A decode-lane call's host split: barrier [t0, t1), routes [t1, t2), waves [t2, now).
        fn noteHost(self: *Self, t0: u64, t1: u64, t2: u64) void {
            const t3 = timeline.now();
            self.host.calls += 1;
            self.host.barrier_ns += t1 -| t0;
            self.host.route_ns += t2 -| t1;
            self.host.wave_ns += t3 -| t2;
        }

        /// The read pool's wall time with a read in flight (ns): the timeline's read gauge.
        fn readGauge(self: *const Self) u64 {
            return @intCast(@max(self.stream.pool.readGauge()[4], 0));
        }

        /// The wide lane: the weighted sum `[n, hidden]`.
        fn callWide(self: *Self, g: *G, layer: u32, x: T, indices: T, scores: T, n: u32, k: u32) !T {
            const a = self.a;
            const w = &self.wide;
            const n_ids = n * k;
            // The staged routes this call does not take (a bank layer it routes nothing on) go back at its end.
            defer self.dropStaged();
            const tb = pt.now();
            try w.ids.resize(a, n_ids);
            _ = try g.hostIds(indices, w.ids.items);
            pt.chargeRouted(.barrier, tb);
            w.pos.clearRetainingCapacity();
            for (w.kept.items) |o| g.release(o);
            w.kept.clearRetainingCapacity();
            w.window = .{};
            // x as the math's prefill reads it (`beginWide`: GLM-5.3's kernels' f16 copy, made once for the call and
            // dropped with its waves), else x.
            const copy: ?T = if (@hasDecl(M, "beginWide")) try self.math.beginWide(g, x) else null;
            defer if (copy) |c| g.drop(c);
            for (0..bpl) |side| try self.wideBank(g, layer, @intCast(side), copy orelse x, k);
            return self.wideJoin(g, scores, x, n, k);
        }

        /// The wide lane's groups on stream layer `bpl x layer + side`: the routed rows whose expert it holds, their
        /// outputs appended to `wide.kept` and their positions to `wide.pos`.
        fn wideBank(self: *Self, g: *G, layer: u32, side: u32, x: T, k: u32) !void {
            const a = self.a;
            const w = &self.wide;
            const sl = bpl * layer + side;
            // An empty bank layer: nothing routes on it.
            if (bpl > 1) if (self.stream.bank.slots[sl].empty()) return;
            const group_n = self.stream.max_route_ids;
            var tp = pt.now();
            try w.first.resize(a, self.n_experts);
            @memset(w.first.items, -1);
            try w.count.resize(a, self.n_experts);
            @memset(w.count.items, 0);
            w.distinct.clearRetainingCapacity();
            w.side_ids.clearRetainingCapacity();
            for (w.ids.items) |e| {
                if (bpl > 1 and self.stream.bank.streamLayer(layer, e) != sl) continue;
                try w.side_ids.append(a, e);
                w.count.items[e] += 1;
                if (w.first.items[e] < 0) {
                    w.first.items[e] = 0;
                    try w.distinct.append(a, e);
                }
            }
            if (w.distinct.items.len == 0) return;
            // Hottest first (rows descending, ties by id): the first groups' slots are the seed's.
            std.sort.pdq(u16, w.distinct.items, @as([]const u32, w.count.items), struct {
                fn lt(cnt: []const u32, p: u16, q: u16) bool {
                    return if (cnt[p] != cnt[q]) cnt[p] > cnt[q] else p < q;
                }
            }.lt);
            pt.chargeRouted(.barrier, tp);
            tp = pt.now();
            try self.stream.awaitReadAhead(sl);
            pt.chargeRouted(.ahead, tp);
            tp = pt.now();
            try self.stream.seedPrefill(sl, w.side_ids.items);
            // The groups: the bank layer's residents (hottest first), then its misses read at the layer's start
            // (`stageMisses`, as their routes took them), then the rest (hottest first). Every resident is routed before
            // any other miss is planned, so no miss evicts a resident whose group is still to come; each expert is read
            // at most once in the call.
            const policy = &self.stream.layers[sl].policy;
            const st = &self.staged;
            const staged = st.layer != null and st.layer.? == layer;
            try w.staged_mark.resize(a, self.n_experts);
            @memset(w.staged_mark.items, false);
            // The staged routes of this bank layer, and those of the others still holding a window.
            var n_staged: usize = 0;
            var held_other: usize = 0;
            if (staged) for (0..st.n_routes) |ri| {
                if (st.routes[ri] == null) continue;
                if (st.sls[ri] != sl) {
                    held_other += 1;
                    continue;
                }
                n_staged += 1;
                for (st.experts.items[st.bounds[ri]..st.bounds[ri + 1]]) |e| w.staged_mark.items[e] = true;
            };
            w.order.clearRetainingCapacity();
            w.bounds.clearRetainingCapacity();
            try w.bounds.append(a, 0);
            var first_staged: usize = 0;
            for ([_]bool{ true, false }) |resident| {
                for (w.distinct.items) |e| if ((policy.slotOf(e) != null) == resident and !w.staged_mark.items[e]) {
                    if (w.order.items.len - w.bounds.items[w.bounds.items.len - 1] == group_n) try w.bounds.append(a, @intCast(w.order.items.len));
                    try w.order.append(a, e);
                };
                if (w.order.items.len > w.bounds.items[w.bounds.items.len - 1]) try w.bounds.append(a, @intCast(w.order.items.len));
                if (!resident) continue;
                // The staged routes' groups, between the residents' and the rest's.
                first_staged = w.bounds.items.len - 1;
                if (n_staged > 0) for (0..st.n_routes) |ri| if (st.routes[ri] != null and st.sls[ri] == sl) {
                    try w.order.appendSlice(a, st.experts.items[st.bounds[ri]..st.bounds[ri + 1]]);
                    try w.bounds.append(a, @intCast(w.order.items.len));
                };
            }
            const n_groups = w.bounds.items.len - 1;
            try w.egroup.resize(a, self.n_experts);
            for (0..n_groups) |gi| for (w.order.items[w.bounds.items[gi]..w.bounds.items[gi + 1]], w.bounds.items[gi]..) |e, i| {
                w.first.items[e] = @intCast(i);
                w.egroup.items[e] = @intCast(gi);
            };
            try w.groute.resize(a, n_groups);
            @memset(w.groute.items, null);
            // Windows held: the staged routes (this bank layer's, taken here, and the others').
            var live: usize = held_other;
            errdefer for (w.groute.items) |rt| if (rt) |r| self.stream.release(r);
            if (n_staged > 0) {
                var gs = first_staged;
                for (0..st.n_routes) |ri| if (st.routes[ri] != null and st.sls[ri] == sl) {
                    w.groute.items[gs] = st.routes[ri];
                    st.routes[ri] = null;
                    gs += 1;
                };
                live += n_staged;
            }
            // The bank layer's routed rows bucketed by group once (a counting sort, each group's rows in row order; a row
            // of another bank layer's expert has no place here).
            try w.group_at.resize(a, n_groups + 1);
            @memset(w.group_at.items, 0);
            for (w.ids.items) |e| if (w.first.items[e] >= 0) {
                w.group_at.items[@as(usize, w.egroup.items[e]) + 1] += 1;
            };
            for (1..n_groups + 1) |gi| w.group_at.items[gi] += w.group_at.items[gi - 1];
            try w.by_group.resize(a, w.side_ids.items.len);
            try w.slot.resize(a, n_groups);
            @memcpy(w.slot.items, w.group_at.items[0..n_groups]);
            for (w.ids.items, 0..) |e, row| {
                if (w.first.items[e] < 0) continue;
                const gi = w.egroup.items[e];
                w.by_group.items[w.slot.items[gi]] = @intCast(row);
                w.slot.items[gi] += 1;
            }
            const depth: usize = self.opt.wide_depth;
            // Routes ahead, in group order, while windows are free.
            var next: usize = 0;
            const ahead = struct {
                fn f(slf: *Self, wd: *Wide, lyr: u32, nxt: *usize, lv: *usize, dp: usize) !void {
                    while (nxt.* < wd.groute.items.len and (wd.groute.items[nxt.*] != null or lv.* < dp)) : (nxt.* += 1) {
                        if (wd.groute.items[nxt.*] != null) continue;
                        wd.groute.items[nxt.*] = try slf.stream.route(lyr, wd.order.items[wd.bounds.items[nxt.*]..wd.bounds.items[nxt.* + 1]], &.{});
                        lv.* += 1;
                    }
                }
            }.f;
            try ahead(self, w, sl, &next, &live, depth);
            pt.chargeRouted(.route, tp);
            // Each group's waves committed as soon as they are built; the group before it is then drained and its
            // slots go back, so the GPU runs one group while the host builds the next.
            var prev: ?struct { gi: usize, k0: usize } = null;
            for (0..n_groups) |gi| {
                const start = w.bounds.items[gi];
                if (w.groute.items[gi] == null) {
                    // No window was free for it: the group before it drains first.
                    if (prev) |pv| try self.drainGroup(g, w, sl, pv.gi, w.kept.items[pv.k0..], &next, &live, depth, ahead);
                    prev = null;
                }
                const r = w.groute.items[gi].?;
                const tw = pt.now();
                for (0..r.n_parts) |p| {
                    try self.stream.waitGu(r, @intCast(p));
                    try self.stream.waitDown(r, @intCast(p));
                }
                pt.chargeRouted(.wait, tw);
                const tc = pt.now();
                var refs: [max_route_ids]SlotRef = undefined;
                _ = self.stream.refsOf(r, &refs);
                const k0 = w.kept.items.len;
                const m = g.mark();
                for ([_]BankKind{ .base, .ext, .transient }) |kind| {
                    w.slot.clearRetainingCapacity();
                    w.act.clearRetainingCapacity();
                    const p0 = w.pos.items.len;
                    for (w.by_group.items[w.group_at.items[gi]..w.group_at.items[gi + 1]]) |row| {
                        const fi: usize = @intCast(w.first.items[w.ids.items[row]]);
                        const ref = refs[fi - start];
                        if (ref.bank != kind) continue;
                        try w.slot.append(a, ref.row);
                        try w.act.append(a, @intCast(row / k));
                        try w.pos.append(a, @intCast(row));
                    }
                    if (w.slot.items.len == 0) continue;
                    const arrays = self.banks[sl][@backingInt(kind)] orelse return error.SlotArraysUnbound;
                    // The group's rows of this bank in slices (each slice's transient bounded, `group_slice_rows`), at most
                    // the slice window's in flight.
                    var s0: usize = 0;
                    while (s0 < w.slot.items.len) : (s0 += glm.group_slice_rows) {
                        const s1 = @min(s0 + glm.group_slice_rows, w.slot.items.len);
                        try w.window.admit(g, w.kept.items);
                        const y = try self.math.prefill(g, sl, x, .{ .slot = w.slot.items[s0..s1], .act_row = w.act.items[s0..s1] }, arrays);
                        try w.kept.append(a, g.keep(y));
                        try w.window.commit(g, w.kept.items, w.kept.items.len - 1);
                    }
                    std.debug.assert(w.pos.items.len - p0 == w.slot.items.len);
                }
                try self.math.finishPrefill(g);
                try g.asyncEval(w.kept.items[k0..]);
                g.resetTo(m);
                pt.chargeRouted(.encode, tc);
                if (prev) |pv| try self.drainGroup(g, w, sl, pv.gi, w.kept.items[pv.k0..k0], &next, &live, depth, ahead);
                prev = .{ .gi = gi, .k0 = k0 };
            }
            if (prev) |pv| try self.drainGroup(g, w, sl, pv.gi, w.kept.items[pv.k0..], &next, &live, depth, ahead);
        }

        /// The wide lane's join: every routed row's output in routed order, then the combine in token slices.
        fn wideJoin(self: *Self, g: *G, scores: T, x: T, n: u32, k: u32) !T {
            const a = self.a;
            const w = &self.wide;
            const n_ids = n * k;
            try w.inv.resize(a, n_ids);
            // On the GPU the combine reads each routed row where its group's call left it (no join).
            if (comptime G == ops.MlxOps) if (self.combine_kernel) |kern| if (w.kept.items.len <= max_combine_parts) {
                const tb = pt.now();
                defer if (pt.enabled) pt.chargeRouted(.combine, tb);
                var j: usize = 0;
                for (w.kept.items, 0..) |part, pi| for (0..@intCast(g.shapeOf(part).dim(0))) |row| {
                    w.inv.items[w.pos.items[j]] = @as(u32, @intCast(pi)) << 24 | @as(u32, @intCast(row));
                    j += 1;
                };
                const loc = try g.hostArray(std.mem.sliceAsBytes(w.inv.items), &.{@intCast(n_ids)}, .uint32);
                const out = try combineOnGpu(kern, g, w.kept.items, loc, scores, n, k, self.hidden, g.dtypeOf(x));
                // The combine holds the parts until it is evaluated.
                for (w.kept.items) |o| g.release(o);
                w.kept.clearRetainingCapacity();
                w.window = .{};
                return out;
            };
            // The join: every routed row's output in routed order, then the combine in token slices.
            const tj = pt.now();
            const joined = try g.concat(w.kept.items, 0);
            try g.evalAll(&.{joined});
            pt.chargeRouted(.join, tj);
            const tb = pt.now();
            defer if (pt.enabled) pt.chargeRouted(.combine, tb);
            for (w.kept.items) |o| g.release(o);
            w.kept.clearRetainingCapacity();
            w.window = .{};
            for (w.pos.items, 0..) |p, j| w.inv.items[p] = @intCast(j);
            if (comptime G == ops.MlxOps) if (self.combine_kernel) |kern| {
                const inv = try g.hostArray(std.mem.sliceAsBytes(w.inv.items), &.{@intCast(n_ids)}, .uint32);
                return combineOnGpu(kern, g, &.{joined}, inv, scores, n, k, self.hidden, g.dtypeOf(x));
            };
            var outs: std.ArrayList(T) = .empty;
            defer outs.deinit(a);
            const ts: u32 = @intCast(glm.combine_slice_tokens);
            var t0: u32 = 0;
            while (t0 < n) : (t0 += ts) {
                const t1 = @min(t0 + ts, n);
                const rows: c_int = @intCast((t1 - t0) * k);
                const ord = try g.hostArray(std.mem.sliceAsBytes(w.inv.items[t0 * k .. t1 * k]), &.{rows}, .uint32);
                const y = try g.reshape(try g.take(joined, ord, 0), &.{ @intCast(t1 - t0), @intCast(k), self.hidden });
                const s = try g.slice(scores, &.{ @intCast(t0), 0 }, &.{ @intCast(t1), @intCast(k) }, &.{ 1, 1 });
                try outs.append(a, try combine(g, y, s, g.dtypeOf(x)));
            }
            return if (outs.items.len == 1) outs.items[0] else g.concat(outs.items, 0);
        }
    };
}

test "glm experts: the wide lane's GPU combine over its parts equals the op chain's bits at GLM-5.3's hidden size" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    var g = try ops.MlxOps.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const n: u32 = 300;
    const k: u32 = glm.routed_top_k;
    const hidden: c_int = 6144;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();
    const yv = try a.alloc(f32, n * k * @as(usize, @intCast(hidden)));
    defer a.free(yv);
    for (yv) |*v| v.* = rand.floatNorm(f32);
    const wv = try a.alloc(f32, n * k);
    defer a.free(wv);
    for (wv) |*v| v.* = rand.float(f32);
    // The joined rows in a shuffled order and its inverse, as the wide lane's groups leave them.
    const inv = try a.alloc(u32, n * k);
    defer a.free(inv);
    for (inv, 0..) |*v, i| v.* = @intCast(i);
    rand.shuffle(u32, inv);
    const joined = try g.astype(try g.hostArray(std.mem.sliceAsBytes(yv), &.{ @intCast(n * k), hidden }, .float32), .bfloat16);
    const scores = try g.hostArray(std.mem.sliceAsBytes(wv), &.{ @intCast(n), @intCast(k) }, .float32);
    const ord = try g.hostArray(std.mem.sliceAsBytes(inv), &.{@intCast(n * k)}, .uint32);
    // The rows in 3 parts, each row's place as (part, row).
    const cuts = [_]c_int{ 0, 700, 1900, @intCast(n * k) };
    var parts: [3]ops.MlxOps.T = undefined;
    for (&parts, 0..) |*p, i| p.* = try g.slice(joined, &.{ cuts[i], 0 }, &.{ cuts[i + 1], hidden }, &.{ 1, 1 });
    const locv = try a.alloc(u32, n * k);
    defer a.free(locv);
    for (inv, locv) |r, *l| {
        const pi: u32 = if (r < cuts[1]) 0 else if (r < cuts[2]) 1 else 2;
        l.* = pi << 24 | (r - @as(u32, @intCast(cuts[pi])));
    }
    const loc = try g.hostArray(std.mem.sliceAsBytes(locv), &.{@intCast(n * k)}, .uint32);
    const got = try combineOnGpu(&set.bound, &g, &parts, loc, scores, n, k, hidden, .bfloat16);
    const y = try g.reshape(try g.take(joined, ord, 0), &.{ @intCast(n), @intCast(k), hidden });
    const want = try g.astype(try g.sum(try g.mul(y, try g.expandDims(scores, -1)), -2, false), .bfloat16);
    const same = try g.astype(try g.equal(got, want), .float32);
    const all = try g.sum(try g.sum(same, -1, false), -1, false);
    var out: [1]f32 = undefined;
    _ = try g.hostF32(all, &out);
    try std.testing.expectEqual(@as(f32, @floatFromInt(n * @as(u32, @intCast(hidden)))), out[0]);
}

/// A random 4-bit affine projection `[rows.., out, in]` as mx.quantize stores it: codes at random, scales near
/// 0.08 / 15, biases centring the codes.
fn testAffine4(g: *ops.MlxOps, a: std.mem.Allocator, rand: std.Random, lead: ?c_int, out: c_int, in: c_int) !struct { w: ops.MlxOps.T, s: ops.MlxOps.T, b: ops.MlxOps.T } {
    const rows: usize = @intCast((lead orelse 1) * out);
    const words = try a.alloc(u32, rows * @as(usize, @intCast(@divExact(in, 8))));
    defer a.free(words);
    rand.bytes(std.mem.sliceAsBytes(words));
    const groups = rows * @as(usize, @intCast(@divExact(in, 64)));
    const sv = try a.alloc(f32, 2 * groups);
    defer a.free(sv);
    const scale: f32 = 0.08 / 15.0;
    for (sv[0..groups], sv[groups..]) |*s, *b| {
        s.* = scale * (0.75 + 0.5 * rand.float(f32));
        b.* = -7.5 * scale * (0.75 + 0.5 * rand.float(f32));
    }
    var ws: [3]c_int = undefined;
    var ss: [3]c_int = undefined;
    const rank: usize = if (lead != null) 3 else 2;
    if (lead) |l| {
        ws = .{ l, out, @divExact(in, 8) };
        ss = .{ l, out, @divExact(in, 64) };
    } else {
        ws = .{ out, @divExact(in, 8), 0 };
        ss = .{ out, @divExact(in, 64), 0 };
    }
    return .{
        .w = try g.hostArray(std.mem.sliceAsBytes(words), ws[0..rank], .uint32),
        .s = try g.astype(try g.hostArray(std.mem.sliceAsBytes(sv[0..groups]), ss[0..rank], .float32), .bfloat16),
        .b = try g.astype(try g.hostArray(std.mem.sliceAsBytes(sv[groups..]), ss[0..rank], .float32), .bfloat16),
    };
}

test "glm experts: the resident fused decode launches give the stock route's bits (gathers, activation, combine, shared expert, add) at GLM-5.3's shapes and the small instance" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    _ = env.get(.DSV41_PHASE0B_MLX) orelse return error.SkipZigTest;
    const a = std.testing.allocator;
    const graph = @import("graph.zig");
    const quant = sdk_ext.quant;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try ops.MlxOps.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const k: u32 = glm.routed_top_k;
    const params: quant.GatherQmm.Params = .{ .mode = .affine, .bits = 4, .group_size = glm.group_size };
    var prng = std.Random.DefaultPrng.init(0x61f);
    const rand = prng.random();
    for (trunk.fused_instances) |inst| {
        const hidden: c_int = @intCast(inst.hidden);
        const inter: c_int = @intCast(inst.inter);
        const slots: u32 = 12;
        const m0 = g.mark();
        defer g.resetTo(m0);
        const gate = try testAffine4(&g, a, rand, @intCast(slots), inter, hidden);
        const up = try testAffine4(&g, a, rand, @intCast(slots), inter, hidden);
        const down = try testAffine4(&g, a, rand, @intCast(slots), hidden, inter);
        const A = quant.GatherQmm.Arrays(ops.MlxOps.T);
        const bank: quant.BankArrays(A) = .{ .gate = .{ .w = gate.w, .scales = gate.s, .biases = gate.b }, .up = .{ .w = up.w, .scales = up.s, .biases = up.b }, .down = .{ .w = down.w, .scales = down.s, .biases = down.b } };
        const sg = try testAffine4(&g, a, rand, null, inter, hidden);
        const su = try testAffine4(&g, a, rand, null, inter, hidden);
        const sd = try testAffine4(&g, a, rand, null, hidden, inter);
        const shared: graph.Mlp = .{ .gate = .{ .w = sg.w, .s = sg.s, .b = sg.b, .bits = 4 }, .up = .{ .w = su.w, .s = su.s, .b = su.b, .bits = 4 }, .down = .{ .w = sd.w, .s = sd.s, .b = sd.b, .bits = 4 } };
        // 16 experts over the 12 rows' first 12 (the map a permutation), so the ids and the rows differ.
        var map_v: [16]u32 = undefined;
        for (&map_v, 0..) |*v, e| v.* = @intCast((e * 5 + 3) % slots);
        const map = try g.hostArray(std.mem.sliceAsBytes(&map_v), &.{16}, .uint32);
        var differ: u32 = 0;
        var differ_em: u32 = 0;
        for (0..6) |trial| {
            const m = g.mark();
            defer g.resetTo(m);
            const xv = try a.alloc(f32, @intCast(hidden));
            defer a.free(xv);
            for (xv) |*v| v.* = rand.floatNorm(f32) * (if (trial == 5) @as(f32, 6) else 1);
            const x = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xv), &.{ 1, hidden }, .float32), .bfloat16);
            var ids_v: [8]i32 = undefined;
            var rows_v: [8]u32 = undefined;
            var w_v: [8]f32 = undefined;
            for (&ids_v, &rows_v, &w_v, 0..) |*id, *row, *w, j| {
                id.* = @intCast((trial * 3 + j * 7) % 12);
                row.* = map_v[@intCast(id.*)];
                w.* = 0.05 + rand.float(f32);
            }
            const indices = try g.hostArray(std.mem.sliceAsBytes(&ids_v), &.{ 1, 8 }, .int32);
            const scores = try g.hostArray(std.mem.sliceAsBytes(&w_v), &.{ 1, 8 }, .float32);
            const got = try fusedOnGpu(&set.bound, &g, x, indices, map, scores, bank, shared, false, null);
            const got_em = try fusedOnGpu(&set.bound, &g, x, indices, map, scores, bank, shared, true, null);
            // The stock route: the hit wave's gathers over the rows, the activation, the down gather, the combine,
            // the shared expert (`graph.mlp`), the add.
            const tok: [8]i32 = @splat(0);
            const xs = try g.take(x, try g.hostArray(std.mem.sliceAsBytes(&tok), &.{8}, .int32), 0);
            const rows = try g.hostArray(std.mem.sliceAsBytes(&rows_v), &.{8}, .uint32);
            const gg = try quant.GatherQmm.gatherMatmul(ops.MlxOps, &g, &params, xs, bank.gate, rows, false);
            const uu = try quant.GatherQmm.gatherMatmul(ops.MlxOps, &g, &params, xs, bank.up, rows, false);
            const h = try quant.activation(ops.MlxOps, &g, .swiglu, gg, uu);
            const y = try g.reshape(try quant.GatherQmm.gatherMatmul(ops.MlxOps, &g, &params, h, bank.down, rows, false), &.{ 1, 8, hidden });
            const routed = try g.astype(try g.sum(try g.mul(y, try g.expandDims(scores, -1)), -2, false), .bfloat16);
            const want = try g.add(routed, try graph.mlp(&g, shared, x));
            const same = try g.sum(try g.astype(try g.equal(got, want), .float32), -1, false);
            var eq: [1]f32 = undefined;
            _ = try g.hostF32(same, &eq);
            differ += @as(u32, @intCast(hidden)) - @as(u32, @intFromFloat(eq[0]));
            // bits, not values (equal() would take -0 for 0): the two outputs' bytes, a bf16 at a time
            try g.evalAll(&.{ got, got_em });
            const b0 = std.mem.bytesAsSlice(u16, try g.hostBytes(got));
            const b1 = std.mem.bytesAsSlice(u16, try g.hostBytes(got_em));
            for (b0, b1) |p, q| differ_em += @intFromBool(p != q);
        }
        std.debug.print("GLM-FUSED kernels at H {d}, N {d}, K {d}: 6 rows, {d} of {d} values differ from the stock route; expert-major: {d} differ from the fused route's bits\n", .{ inst.hidden, inst.inter, k, differ, 6 * inst.hidden, differ_em });
        try std.testing.expectEqual(@as(u32, 0), differ);
        try std.testing.expectEqual(@as(u32, 0), differ_em);
        // Multi-row deduplicated verify (`dec_up_mr` + `dec_down_mr`) for R = 2, 3, 4, 6, 8, 12, 16 with 0%, ~50%, and 100% expert collisions.
        var differ_mr: u32 = 0;
        for ([_]u32{ 2, 3, 4, 6, 8, 12, 16 }) |rows| {
            for (0..3) |pat| {
                const m = g.mark();
                defer g.resetTo(m);
                const xv = try a.alloc(f32, rows * inst.hidden);
                defer a.free(xv);
                for (xv) |*v| v.* = rand.floatNorm(f32);
                const x = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xv), &.{ @intCast(rows), hidden }, .float32), .bfloat16);
                const ids_v = try a.alloc(i32, rows * 8);
                defer a.free(ids_v);
                const w_v = try a.alloc(f32, rows * 8);
                defer a.free(w_v);
                for (0..rows) |r| {
                    for (0..8) |j| {
                        ids_v[r * 8 + j] = switch (pat) {
                            0 => @intCast((r * 2 + j) % 12), // partial collisions
                            1 => @intCast(j),                // 100% collision across all R rows (>4 rows at R=6,8!)
                            else => @intCast((r * 5 + j * 3) % 12),
                        };
                        w_v[r * 8 + j] = 0.05 + rand.float(f32);
                    }
                }
                const indices = try g.hostArray(std.mem.sliceAsBytes(ids_v), &.{ @intCast(rows), 8 }, .int32);
                const scores = try g.hostArray(std.mem.sliceAsBytes(w_v), &.{ @intCast(rows), 8 }, .float32);
                const got_mr = try fusedMrOnGpu(&set.bound, &g, x, indices, map, scores, bank, shared, x);
                var want_parts: [16]ops.MlxOps.T = undefined;
                for (0..rows) |r| {
                    const ir: c_int = @intCast(r);
                    const xi = try g.slice(x, &.{ ir, 0 }, &.{ ir + 1, hidden }, &.{ 1, 1 });
                    const ii = try g.slice(indices, &.{ ir, 0 }, &.{ ir + 1, 8 }, &.{ 1, 1 });
                    const si = try g.slice(scores, &.{ ir, 0 }, &.{ ir + 1, 8 }, &.{ 1, 1 });
                    want_parts[r] = try g.add(xi, try fusedOnGpu(&set.bound, &g, xi, ii, map, si, bank, shared, true, null));
                }
                const want_mr = try g.concat(want_parts[0..rows], 0);
                try g.evalAll(&.{ got_mr, want_mr });
                const bm0 = std.mem.bytesAsSlice(u16, try g.hostBytes(got_mr));
                const bm1 = std.mem.bytesAsSlice(u16, try g.hostBytes(want_mr));
                for (bm0, bm1) |p, q| differ_mr += @intFromBool(p != q);
            }
        }
        std.debug.print("GLM-FUSED-MR kernels at H {d}, N {d}, K {d}: R=2,3,4,6,8 x 3 collision patterns: {d} bits differ from serial fused_em\n", .{ inst.hidden, inst.inter, k, differ_mr });
        try std.testing.expectEqual(@as(u32, 0), differ_mr);
        // Zero-sync resident prompt MoE (`residentWideOnGpu`: `moe_prep` + `gather_qmm_nax` + `prefill_combine`)
        // at N=64 (exercises both NAX M/E >= 4 and small-chunk paths), 0 bit diffs vs stock sorted `gather_qmm` + add(shared) + add(res).
        {
            const m = g.mark();
            defer g.resetTo(m);
            const n_tok: u32 = 64;
            const m_tot: u32 = n_tok * k;
            const xv = try a.alloc(f32, n_tok * inst.hidden);
            defer a.free(xv);
            const sv = try a.alloc(f32, n_tok * inst.hidden);
            defer a.free(sv);
            const rv = try a.alloc(f32, n_tok * inst.hidden);
            defer a.free(rv);
            for (xv, sv, rv) |*vx, *vs, *vr| {
                vx.* = rand.floatNorm(f32);
                vs.* = rand.floatNorm(f32) * 0.5;
                vr.* = rand.floatNorm(f32) * 0.5;
            }
            const x_p = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xv), &.{ @intCast(n_tok), hidden }, .float32), .bfloat16);
            const sh_p = try g.astype(try g.hostArray(std.mem.sliceAsBytes(sv), &.{ @intCast(n_tok), hidden }, .float32), .bfloat16);
            const res_p = try g.astype(try g.hostArray(std.mem.sliceAsBytes(rv), &.{ @intCast(n_tok), hidden }, .float32), .bfloat16);
            const ids_p = try a.alloc(i32, m_tot);
            defer a.free(ids_p);
            const w_p = try a.alloc(f32, m_tot);
            defer a.free(w_p);
            for (0..n_tok) |t| {
                for (0..k) |j| {
                    ids_p[t * k + j] = @intCast((t * 5 + j * 3) % 12);
                    w_p[t * k + j] = 0.05 + rand.float(f32) * 0.25;
                }
            }
            const idx_p = try g.hostArray(std.mem.sliceAsBytes(ids_p), &.{ @intCast(n_tok), @intCast(k) }, .int32);
            const sc_p = try g.hostArray(std.mem.sliceAsBytes(w_p), &.{ @intCast(n_tok), @intCast(k) }, .float32);
            const got_p = try residentWideOnGpu(&set.bound, &g, x_p, idx_p, map, sc_p, bank, sh_p, res_p, false);
            const got_nax = try residentWideOnGpu(&set.bound, &g, x_p, idx_p, map, sc_p, bank, sh_p, res_p, true);
            // Reference: stock sorted MLX gather_qmm + silu*up + gather_qmm + combine + add(shared) + add(res).
            const flat_slots = try g.take(map, try g.reshape(idx_p, &.{@intCast(m_tot)}), 0);
            const ord_ref = try g.argsort(flat_slots, 0);
            const rhs_ref = try g.take(flat_slots, ord_ref, 0);
            const kv_u32 = [1]u32{k};
            const rmap_ref = try g.floorDiv(ord_ref, try g.hostArray(std.mem.sliceAsBytes(&kv_u32), &.{1}, .uint32));
            const x_rep_ref = try g.take(try g.reshape(x_p, &.{ @intCast(n_tok), 1, hidden }), rmap_ref, 0);
            const gg_r = try g.gatherMatmul(x_rep_ref, bank.gate.w, bank.gate.scales, bank.gate.biases, rhs_ref, 4, glm.group_size, .affine, true);
            const uu_r = try g.gatherMatmul(x_rep_ref, bank.up.w, bank.up.scales, bank.up.biases, rhs_ref, 4, glm.group_size, .affine, true);
            const h_r = try g.mul(try g.silu(gg_r), uu_r);
            const y_r = try g.reshape(try g.gatherMatmul(h_r, bank.down.w, bank.down.scales, bank.down.biases, rhs_ref, 4, glm.group_size, .affine, true), &.{ @intCast(m_tot), hidden });
            const inv_ref = try g.argsort(ord_ref, 0);
            const y_un = try g.reshape(try g.take(y_r, inv_ref, 0), &.{ @intCast(n_tok), @intCast(k), hidden });
            const routed_r = try g.astype(try g.sum(try g.mul(y_un, try g.expandDims(sc_p, -1)), -2, false), .bfloat16);
            const want_p = try g.add(res_p, try g.add(routed_r, sh_p));
            try g.evalAll(&.{ got_p, got_nax, want_p });
            const bp0 = std.mem.bytesAsSlice(u16, try g.hostBytes(got_p));
            const bpn = std.mem.bytesAsSlice(u16, try g.hostBytes(got_nax));
            const bp1 = std.mem.bytesAsSlice(u16, try g.hostBytes(want_p));
            var differ_p: u32 = 0;
            var differ_n: u32 = 0;
            for (bp0, bpn, bp1) |p, pn, q| {
                differ_p += @intFromBool(p != q);
                differ_n += @intFromBool(pn != q);
            }
            std.debug.print("GLM-RESIDENT-PREFILL at H {d}, N {d}, K {d}: {d} tokens x {d} slots: mlx-mapped={d} bits differ, nax={d} bits differ\n", .{ inst.hidden, inst.inter, k, n_tok, k, differ_p, differ_n });
            try std.testing.expectEqual(@as(u32, 0), differ_p);
        }
    }
}

test "glm experts: the fused decode launches, glm53-fused's and expert-major, timed at GLM-5.3's shapes over a bank larger than the caches (GLM53_EXPMAJ_BENCH=experts,layers,reps)" {
    if (comptime !host_caps.glm) return error.SkipZigTest;
    const spec = env.span(.GLM53_EXPMAJ_BENCH) orelse return error.SkipZigTest;
    var vals: [3]u32 = .{ 64, 20, 15 };
    var it = std.mem.tokenizeScalar(u8, spec, ',');
    var vi: usize = 0;
    while (it.next()) |t| : (vi += 1) {
        if (vi >= vals.len) return error.BadOpts;
        vals[vi] = try std.fmt.parseInt(u32, std.mem.trim(u8, t, " "), 10);
    }
    const n_exp = vals[0];
    const layers = vals[1];
    const reps = vals[2];
    if (n_exp < 8 or n_exp > 256 or layers < 1 or layers > 78 or reps < 3) return error.BadOpts;
    const a = std.testing.allocator;
    const graph = @import("graph.zig");
    const quant = sdk_ext.quant;
    const s = mlx.mlx_default_gpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    if (!mlx.streamIsGpu(s) or mlx.virtualGpu()) return error.SkipZigTest;
    var g = try ops.MlxOps.init(a, s);
    defer g.deinit();
    const set = try trunk.openForTest(a, s);
    defer set.deinit();
    const inst = trunk.fused_instances[0];
    const hidden: c_int = @intCast(inst.hidden);
    const inter: c_int = @intCast(inst.inter);
    var prng = std.Random.DefaultPrng.init(0x3e4);
    const rand = prng.random();
    // One bank of n_exp experts at GLM-5.3's shapes and one shared expert; each layer of a run picks 8 other experts
    // (the bank a layer's: the bytes a step streams are a real step's, the experts mostly not in the caches).
    const gate = try testAffine4(&g, a, rand, @intCast(n_exp), inter, hidden);
    const up = try testAffine4(&g, a, rand, @intCast(n_exp), inter, hidden);
    const down = try testAffine4(&g, a, rand, @intCast(n_exp), hidden, inter);
    const A = quant.GatherQmm.Arrays(ops.MlxOps.T);
    const bank: quant.BankArrays(A) = .{ .gate = .{ .w = gate.w, .scales = gate.s, .biases = gate.b }, .up = .{ .w = up.w, .scales = up.s, .biases = up.b }, .down = .{ .w = down.w, .scales = down.s, .biases = down.b } };
    const sg = try testAffine4(&g, a, rand, null, inter, hidden);
    const su = try testAffine4(&g, a, rand, null, inter, hidden);
    const sd = try testAffine4(&g, a, rand, null, hidden, inter);
    const shared: graph.Mlp = .{ .gate = .{ .w = sg.w, .s = sg.s, .b = sg.b, .bits = 4 }, .up = .{ .w = su.w, .s = su.s, .b = su.b, .bits = 4 }, .down = .{ .w = sd.w, .s = sd.s, .b = sd.b, .bits = 4 } };
    const map_v = try a.alloc(u32, n_exp);
    defer a.free(map_v);
    for (map_v, 0..) |*v, e| v.* = @intCast(e);
    const map = try g.hostArray(std.mem.sliceAsBytes(map_v), &.{@intCast(n_exp)}, .uint32);
    const xv = try a.alloc(f32, @intCast(hidden));
    defer a.free(xv);
    for (xv) |*v| v.* = rand.floatNorm(f32);
    const x0 = try g.astype(try g.hostArray(std.mem.sliceAsBytes(xv), &.{ 1, hidden }, .float32), .bfloat16);
    try g.evalAll(&.{ gate.w, up.w, down.w, map, x0 });
    const ids = try a.alloc(i32, layers * 8);
    defer a.free(ids);
    const wv = try a.alloc(f32, layers * 8);
    defer a.free(wv);
    for (ids, wv, 0..) |*id, *w, i| {
        id.* = @intCast((i * 37 + (i / 8) * 11) % n_exp);
        w.* = 0.05 + rand.float(f32) * 0.2;
    }
    const Arm = enum { fused, expert_major };
    const ts = try a.alloc(u64, reps * 2);
    defer a.free(ts);
    var digest: [2]u64 = .{ 0, 0 };
    for (0..reps) |rep| for (std.enums.values(Arm)) |arm| {
        const mk = g.mark();
        defer g.resetTo(mk);
        var x = x0;
        var idx: [78]ops.MlxOps.T = undefined;
        var sc: [78]ops.MlxOps.T = undefined;
        for (0..layers) |l| {
            idx[l] = try g.hostArray(std.mem.sliceAsBytes(ids[l * 8 ..][0..8]), &.{ 1, 8 }, .int32);
            sc[l] = try g.hostArray(std.mem.sliceAsBytes(wv[l * 8 ..][0..8]), &.{ 1, 8 }, .float32);
        }
        try g.evalAll(idx[0..layers]);
        try g.evalAll(sc[0..layers]);
        const t0: u64 = @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds);
        // each layer's input the last one's output (a decode step's chain), one evaluation
        for (0..layers) |l| x = try fusedOnGpu(&set.bound, &g, x, idx[l], map, sc[l], bank, shared, arm == .expert_major, null);
        try g.evalAll(&.{x});
        ts[@intFromEnum(arm) * reps + rep] = @as(u64, @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds)) - t0;
        if (rep == 0) digest[@intFromEnum(arm)] = std.hash.Wyhash.hash(0, try g.hostBytes(x));
    };
    var med: [2]f64 = undefined;
    for (&med, 0..) |*m, i| {
        const t = ts[i * reps ..][0..reps];
        std.mem.sort(u64, t, {}, std.sort.asc(u64));
        m.* = @as(f64, @floatFromInt(t[reps / 2])) / 1e3 / @as(f64, @floatFromInt(layers));
    }
    // the bytes a layer streams: 8 routed experts and the shared one, gate + up + down with their scales and biases
    const per_layer: f64 = 9.0 * 3.0 * @as(f64, @floatFromInt(inst.hidden)) * @as(f64, @floatFromInt(inst.inter)) * (0.5 + 4.0 / 64.0);
    std.debug.print("GLM-EXPMAJ bench ({d} experts, {d} layers a run, {d} runs): us a layer fused {d:.1} ({d:.0} GB/s), expert-major {d:.1} ({d:.0} GB/s); last output {s}\n", .{ n_exp, layers, reps, med[0], per_layer / med[0] / 1e3, med[1], per_layer / med[1] / 1e3, if (digest[0] == digest[1]) "the same bits" else "DIFFERS" });
    try std.testing.expectEqual(digest[0], digest[1]);
    // Also benchmark R=4 multi-row deduplicated MoE with ~25% overlap (24 unique routed + 1 shared = 25 experts/layer).
    {
        const rows_mr: u32 = 4;
        const x4v = try a.alloc(f32, rows_mr * @as(usize, @intCast(hidden)));
        defer a.free(x4v);
        for (x4v) |*v| v.* = rand.floatNorm(f32);
        const x40 = try g.astype(try g.hostArray(std.mem.sliceAsBytes(x4v), &.{ rows_mr, hidden }, .float32), .bfloat16);
        try g.evalAll(&.{x40});
        var idx4: [78]ops.MlxOps.T = undefined;
        var sc4: [78]ops.MlxOps.T = undefined;
        var id4b: [rows_mr * 8]i32 = undefined;
        var w4b: [rows_mr * 8]f32 = undefined;
        var uniq_sum: u32 = 0;
        for (0..layers) |l| {
            var seen: [256]bool = @splat(false);
            for (0..rows_mr) |r| {
                for (0..8) |j| {
                    // 2 of 8 experts shared with row 0 -> 26 unique routed (~25% overlap, realistic MTP verify)
                    const e: u32 = if (r > 0 and j < 2) @intCast(id4b[j]) else @intCast((l * 29 + r * 7 + j * 13) % n_exp);
                    id4b[r * 8 + j] = @intCast(e);
                    w4b[r * 8 + j] = 0.125;
                    if (!seen[e]) {
                        seen[e] = true;
                        uniq_sum += 1;
                    }
                }
            }
            idx4[l] = try g.hostArray(std.mem.sliceAsBytes(&id4b), &.{ rows_mr, 8 }, .int32);
            sc4[l] = try g.hostArray(std.mem.sliceAsBytes(&w4b), &.{ rows_mr, 8 }, .float32);
        }
        try g.evalAll(idx4[0..layers]);
        try g.evalAll(sc4[0..layers]);
        var tmr = try a.alloc(u64, reps);
        defer a.free(tmr);
        for (0..reps) |rep| {
            const mk = g.mark();
            defer g.resetTo(mk);
            var xm = x40;
            const t0: u64 = @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds);
            for (0..layers) |l| xm = try fusedMrOnGpu(&set.bound, &g, xm, idx4[l], map, sc4[l], bank, shared, null);
            try g.evalAll(&.{xm});
            tmr[rep] = @as(u64, @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds)) - t0;
        }
        std.mem.sort(u64, tmr, {}, std.sort.asc(u64));
        const us_mr = @as(f64, @floatFromInt(tmr[reps / 2])) / 1e3 / @as(f64, @floatFromInt(layers));
        const avg_u = @as(f64, @floatFromInt(uniq_sum)) / @as(f64, @floatFromInt(layers)) + 1.0;
        const bytes_mr = avg_u * 3.0 * @as(f64, @floatFromInt(inst.hidden)) * @as(f64, @floatFromInt(inst.inter)) * (0.5 + 4.0 / 64.0);
        std.debug.print("GLM-EXPMAJ R=4 MR bench ({d:.1} unique experts/layer): {d:.1} us/layer ({d:.0} GB/s, 75 layers = {d:.1} ms)\n", .{ avg_u, us_mr, bytes_mr / us_mr / 1e3, us_mr * 75.0 / 1e3 });
        // Phase split for R=4: dec_up_mr vs dec_down_mr vs dec_comb.
        const h_dummy = try g.zeros(&.{ rows_mr * 9, inter }, .bfloat16);
        const p_dummy = try g.zeros(&.{ rows_mr * 9, hidden }, .bfloat16);
        const pv4 = [8]i32{ @intCast(rows_mr), 0, 0, 0, 0, 0, 0, 0 };
        const pa4 = try g.hostArray(std.mem.sliceAsBytes(&pv4), &.{8}, .int32);
        try g.evalAll(&.{ h_dummy, p_dummy, pa4 });
        var phase_us: [3]f64 = undefined;
        for (0..3) |ph| {
            for (0..reps) |rep| {
                const mk = g.mark();
                defer g.resetTo(mk);
                var all_out: [78]ops.MlxOps.T = undefined;
                const t0: u64 = @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds);
                for (0..layers) |l| {
                    var outs_p: [1]mlx.mlx_array = undefined;
                    if (ph == 0) {
                        const up_in = [_]mlx.mlx_array{ x40, idx4[l], map, bank.gate.w, bank.gate.scales.?, bank.gate.biases.?, bank.up.w, bank.up.scales.?, bank.up.biases.?, shared.gate.w, shared.gate.s, shared.gate.b, shared.up.w, shared.up.s, shared.up.b, pa4 };
                        const up_cfg = trunk.decUpMrLaunch(rows_mr, 8, @intCast(hidden), @intCast(inter), .bfloat16);
                        try set.bound.apply(.glm_moe_dsa_dec_up_mr, &up_in, &up_cfg, &outs_p);
                    } else if (ph == 1) {
                        const dn_in = [_]mlx.mlx_array{ h_dummy, idx4[l], map, bank.down.w, bank.down.scales.?, bank.down.biases.?, shared.down.w, shared.down.s, shared.down.b, pa4 };
                        const dn_cfg = trunk.decDownMrLaunch(rows_mr, 8, @intCast(hidden), @intCast(inter), .bfloat16);
                        try set.bound.apply(.glm_moe_dsa_dec_down_mr, &dn_in, &dn_cfg, &outs_p);
                    } else {
                        const cb_in = [_]mlx.mlx_array{ p_dummy, sc4[l], x40, pa4 };
                        const cb_cfg = trunk.decCombLaunch(rows_mr, 8, @intCast(hidden), @intCast(inter), .bfloat16);
                        try set.bound.apply(.glm_moe_dsa_dec_comb, &cb_in, &cb_cfg, &outs_p);
                    }
                    all_out[l] = try g.adopt(outs_p[0]);
                }
                try g.evalAll(all_out[0..layers]);
                tmr[rep] = @as(u64, @intCast(std.Io.Timestamp.now(std.testing.io, .awake).nanoseconds)) - t0;
            }
            std.mem.sort(u64, tmr, {}, std.sort.asc(u64));
            phase_us[ph] = @as(f64, @floatFromInt(tmr[reps / 2])) / 1e3 / @as(f64, @floatFromInt(layers));
        }
        std.debug.print("GLM-EXPMAJ R=4 split: up={d:.1}us ({d:.1}ms/75, {d:.0}GB/s) | down={d:.1}us ({d:.1}ms/75, {d:.0}GB/s) | comb={d:.1}us ({d:.1}ms/75)\n", .{
            phase_us[0], phase_us[0] * 75.0 / 1e3, (bytes_mr * 2.0 / 3.0) / phase_us[0] / 1e3,
            phase_us[1], phase_us[1] * 75.0 / 1e3, (bytes_mr / 3.0) / phase_us[1] / 1e3,
            phase_us[2], phase_us[2] * 75.0 / 1e3,
        });
    }
}
