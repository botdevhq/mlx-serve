//! High-throughput prefill and long-context Metal kernels for NemoChonk:
//! - Chunked parallel WY Rank-NH Householder GDP prefill (`gdp_wy_prep.metal` + `gdp_wy_scan.metal`),
//! - Fused causal-skipping DSA sparse indexer scoring (`dsa_indexer_score.metal`),
//! - Split-K shared-KV sparse MQA attention (`sparse_mqa_split.metal`) for small-S long-context decode.

const std = @import("std");
const mlx = @import("../../mlx/ffi.zig");
const device = @import("../../mlx/device.zig");
const kernelSource = @import("../../mlx/kernels.zig").source;

const Array = mlx.mlx_array;
const Stream = mlx.mlx_stream;

pub const GDP_WY_PREP_SOURCE = kernelSource("plugins/nemochonk/kernels/gdp_wy_prep.metal");
pub const GDP_WY_SCAN_SOURCE = kernelSource("plugins/nemochonk/kernels/gdp_wy_scan.metal");
pub const DSA_INDEXER_SCORE_SOURCE = kernelSource("plugins/nemochonk/kernels/dsa_indexer_score.metal");
pub const DSA_INDEXER_SCORE_NAX_SOURCE = kernelSource("plugins/nemochonk/kernels/dsa_indexer_score_nax.metal");
pub const DSA_TOPK_SELECT_SOURCE = kernelSource("plugins/nemochonk/kernels/dsa_topk_select.metal");
pub const SPARSE_MQA_SPLIT_SOURCE = kernelSource("plugins/nemochonk/kernels/sparse_mqa_split.metal");
pub const SPARSE_MQA_NAX_SOURCE = kernelSource("plugins/nemochonk/kernels/sparse_mqa_attn_nax.metal");
pub const MOE_ROUTER_TOPK_SOURCE = kernelSource("plugins/nemochonk/kernels/moe_router_topk.metal");
pub const NAX_HEADER_SOURCE = kernelSource("plugins/nemochonk/kernels/nax_header.metal");
pub const SIMDGROUP_MATRIX_HEADER = "#include <metal_simdgroup_matrix>\n";

const WY_CHUNK: c_int = 8;
const WY_MAX_SLICE: c_int = 4096;

var wy_prep_kernel: ?mlx.mlx_fast_metal_kernel = null;
var wy_scan_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dsa_idx_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dsa_idx_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var dsa_topk_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sparse_split_kernel: ?mlx.mlx_fast_metal_kernel = null;
var sparse_mqa_nax_kernel: ?mlx.mlx_fast_metal_kernel = null;
var router_topk_kernel: ?mlx.mlx_fast_metal_kernel = null;

fn makeKernel(
    name: [*:0]const u8,
    ins: []const [*:0]const u8,
    outs: []const [*:0]const u8,
    source: [*:0]const u8,
    header: [*:0]const u8,
) !mlx.mlx_fast_metal_kernel {
    const in_vec = mlx.mlx_vector_string_new_data(ins.ptr, ins.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(outs.ptr, outs.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(name, in_vec, out_vec, source, header, true, false);
    if (k.ctx == null) return error.MetalKernelCompileFailed;
    return k;
}

fn runKernel(
    k: mlx.mlx_fast_metal_kernel,
    cfg: mlx.mlx_fast_metal_kernel_config,
    inputs: []const Array,
    s: Stream,
    res: []Array,
) !void {
    const iv = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, k, iv, cfg, s));
    if (mlx.mlx_vector_array_size(ov) != res.len) return error.MetalKernelBadOutputCount;
    var got: usize = 0;
    errdefer for (res[0..got]) |a| {
        _ = mlx.mlx_array_free(a);
    };
    for (res, 0..) |*dst, i| {
        dst.* = mlx.mlx_array_new();
        got = i + 1;
        try mlx.check(mlx.mlx_vector_array_get(dst, ov, i));
    }
}

fn ensureContig(a: Array, s: Stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_contiguous(&out, a, false, s));
    return out;
}

// ── 1. Chunked Parallel WY GDP Prefill ──

pub const GdpWyOut = struct {
    o: Array,
    state: Array,
};

fn gdpWySlice(
    s: Stream,
    q: Array,
    k: Array,
    v: Array,
    decay: Array,
    beta_logits: Array,
    a_log: Array,
    dt_bias: Array,
    state_in: Array,
    has_lower_bound: bool,
    lower_bound: f32,
) !GdpWyOut {
    const qsh = mlx.getShape(q); // [B, SEQ, H, DK]
    const vsh = mlx.getShape(v); // [B, SEQ, H, NH, DV]
    const b = qsh[0];
    const seq = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const nh = vsh[3];
    const dv = vsh[4];
    const dt = mlx.mlx_array_dtype(q);
    const bh = b * h;
    const nc: c_int = @divTrunc(seq + WY_CHUNK - 1, WY_CHUNK);
    const m_dim: c_int = WY_CHUNK * nh;

    if (wy_prep_kernel == null) {
        const ins = [_][*:0]const u8{
            "q_in", "k_in", "v_in", "decay", "beta_logits", "a_log", "dt_bias", "lb_arr",
        };
        const outs = [_][*:0]const u8{
            "W_out", "U_out", "K_dec_out", "Q_dec_out", "P_out", "g_end_out",
        };
        wy_prep_kernel = try makeKernel("mlxserve_nemochonk_gdp_wy_prep", &ins, &outs, GDP_WY_PREP_SOURCE, SIMDGROUP_MATRIX_HEADER);
    }
    if (wy_scan_kernel == null) {
        const ins = [_][*:0]const u8{
            "W_in", "U_in", "K_dec_in", "Q_dec_in", "P_in", "g_end_in", "state_in", "seq_arr",
        };
        const outs = [_][*:0]const u8{ "o_out", "state_out" };
        wy_scan_kernel = try makeKernel("mlxserve_nemochonk_gdp_wy_scan", &ins, &outs, GDP_WY_SCAN_SOURCE, SIMDGROUP_MATRIX_HEADER);
    }

    const qc = try ensureContig(q, s);
    defer _ = mlx.mlx_array_free(qc);
    const kc = try ensureContig(k, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try ensureContig(v, s);
    defer _ = mlx.mlx_array_free(vc);
    const dc = try ensureContig(decay, s);
    defer _ = mlx.mlx_array_free(dc);
    const bc = try ensureContig(beta_logits, s);
    defer _ = mlx.mlx_array_free(bc);
    const stc = try ensureContig(state_in, s);
    defer _ = mlx.mlx_array_free(stc);

    const lb_arr = mlx.mlx_array_new_data(&lower_bound, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(lb_arr);

    // Stage 1: parallel WY prep across all NC * B * H chunks.
    const c1 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c1);
    const w_sh = [_]c_int{ bh, nc, m_dim, dk };
    const u_sh = [_]c_int{ bh, nc, m_dim, dv };
    const qd_sh = [_]c_int{ bh, nc, WY_CHUNK, dk };
    const p_sh = [_]c_int{ bh, nc, WY_CHUNK, m_dim };
    const ge_sh = [_]c_int{ bh, nc };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &w_sh, 4, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &u_sh, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &w_sh, 4, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &qd_sh, 4, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &p_sh, 4, .float16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c1, &ge_sh, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c1, 128, nc, bh));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c1, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c1, "T", dt));
    inline for (.{
        .{ "H", h },
        .{ "DK", dk },
        .{ "DV", dv },
        .{ "NH", nh },
        .{ "C", WY_CHUNK },
        .{ "M", m_dim },
        .{ "HAS_LB", @as(c_int, @intFromBool(has_lower_bound)) },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c1, kv[0], kv[1]));

    var prep_outs: [6]Array = undefined;
    try runKernel(wy_prep_kernel.?, c1, &.{ qc, kc, vc, dc, bc, a_log, dt_bias, lb_arr }, s, &prep_outs);
    defer for (prep_outs) |a| {
        _ = mlx.mlx_array_free(a);
    };

    // Stage 2: shared-TG hardware simdgroup_float8x8 MMA chunk scan (up to 8 simdgroups = 64 v-rows/TG).
    const dv_tiles: c_int = @divExact(dv, 8);
    const nsg: c_int = if (@rem(dv_tiles, 8) == 0) 8 else if (@rem(dv_tiles, 4) == 0) 4 else if (@rem(dv_tiles, 2) == 0) 2 else 1;
    const c2 = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(c2);
    const o_sh = [_]c_int{ b, seq, h, dv };
    const st_sh = [_]c_int{ b, h, dv, dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &o_sh, 4, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c2, &st_sh, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c2, nsg * 32, @divExact(dv_tiles, nsg), bh));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c2, nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c2, "T", dt));
    inline for (.{
        .{ "H", h },
        .{ "DK", dk },
        .{ "DV", dv },
        .{ "C", WY_CHUNK },
        .{ "M", m_dim },
        .{ "NSG", nsg },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c2, kv[0], kv[1]));

    const seq_i32: i32 = @intCast(seq);
    const seq_arr = mlx.mlx_array_new_data(&seq_i32, &[_]c_int{1}, 1, .int32);
    defer _ = mlx.mlx_array_free(seq_arr);
    var scan_outs: [2]Array = undefined;
    try runKernel(wy_scan_kernel.?, c2, &.{
        prep_outs[0], prep_outs[1], prep_outs[2], prep_outs[3], prep_outs[4], prep_outs[5], stc, seq_arr,
    }, s, &scan_outs);
    return .{ .o = scan_outs[0], .state = scan_outs[1] };
}

/// Chunked WY GDP prefill for `SEQ >= 64` (slices >4096 sequences to bound workspace RAM).
/// Returns null if shape is outside the WY kernel contract (caller uses sequential `gdpRecurrence`).
pub fn gdpWyPrefill(
    s: Stream,
    q: Array,
    k: Array,
    v: Array,
    decay: Array,
    beta_logits: Array,
    a_log: Array,
    dt_bias: Array,
    state_in: Array,
    has_lower_bound: bool,
    lower_bound: f32,
) !?GdpWyOut {
    if (!mlx.streamIsGpu(s)) return null;
    const qsh = mlx.getShape(q);
    const vsh = mlx.getShape(v);
    if (qsh.len != 4 or vsh.len != 5) return null;
    const b = qsh[0];
    const seq = qsh[1];
    const h = qsh[2];
    const dk = qsh[3];
    const nh = vsh[3];
    const dv = vsh[4];
    const dt = mlx.mlx_array_dtype(q);
    if (b <= 0 or seq < 64 or h <= 0 or nh < 1 or nh > 3) return null;
    if (dk < 32 or dk > 128 or @rem(dk, 32) != 0 or dv < 8 or dv > 128 or @rem(dv, 8) != 0) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;

    const max_slice: c_int = if (h >= 32) 2048 else WY_MAX_SLICE;
    if (seq <= max_slice) {
        return try gdpWySlice(s, q, k, v, decay, beta_logits, a_log, dt_bias, state_in, has_lower_bound, lower_bound);
    }

    // Sub-slice long prefill chunks so per-layer WY workspace stays <= ~245 MiB (Nano H=24 or Flash H=40).
    const parts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(parts);
    var cur_state = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(cur_state);
    try mlx.check(mlx.mlx_array_set(&cur_state, state_in));

    var t0: c_int = 0;
    while (t0 < seq) : (t0 += max_slice) {
        const t1 = @min(seq, t0 + max_slice);
        var qs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qs);
        var ks = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ks);
        var vs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vs);
        var ds = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ds);
        var bs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(bs);
        try mlx.check(mlx.mlx_slice(&qs, q, &[_]c_int{ 0, t0, 0, 0 }, 4, &[_]c_int{ b, t1, h, dk }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
        try mlx.check(mlx.mlx_slice(&ks, k, &[_]c_int{ 0, t0, 0, 0, 0 }, 5, &[_]c_int{ b, t1, h, nh, dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
        try mlx.check(mlx.mlx_slice(&vs, v, &[_]c_int{ 0, t0, 0, 0, 0 }, 5, &[_]c_int{ b, t1, h, nh, dv }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
        try mlx.check(mlx.mlx_slice(&ds, decay, &[_]c_int{ 0, t0, 0 }, 3, &[_]c_int{ b, t1, h }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        try mlx.check(mlx.mlx_slice(&bs, beta_logits, &[_]c_int{ 0, t0, 0, 0 }, 4, &[_]c_int{ b, t1, h, nh }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));

        const sub = try gdpWySlice(s, qs, ks, vs, ds, bs, a_log, dt_bias, cur_state, has_lower_bound, lower_bound);
        _ = mlx.mlx_array_free(cur_state);
        cur_state = sub.state;
        _ = mlx.mlx_vector_array_append_value(parts, sub.o);
        _ = mlx.mlx_array_free(sub.o);
    }

    var o_all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o_all);
    try mlx.check(mlx.mlx_concatenate_axis(&o_all, parts, 1, s));
    return .{ .o = o_all, .state = cur_state };
}

// ── 2. Fused Causal-Skipping DSA Sparse Indexer Scoring ──

/// Computes negated, causally masked DSA indexer scores `[Q, T_KV]` (f32) directly from `iq [Q, IH, IHD]`,
/// `iw [Q, IH]` (f32), and `k_cache [T_KV, K_STRIDE]` (indexer keys at column offset `hd`).
/// Returns null on CPU or unsupported shapes so the caller falls back to MLX matmul.
pub fn dsaIndexerNegScores(
    s: Stream,
    iq: Array, // [Q, IH, IHD] (T)
    iw: Array, // [Q, IH] (f32)
    k_cache: Array, // [T_KV, K_STRIDE] (T)
    hd: c_int,
    past: c_int,
) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const iqsh = mlx.getShape(iq);
    const ksh = mlx.getShape(k_cache);
    if (iqsh.len != 3 or ksh.len != 2) return null;
    const q_len = iqsh[0];
    const ih = iqsh[1];
    const ihd = iqsh[2];
    const t_kv = ksh[0];
    const k_stride = ksh[1];
    const dt = mlx.mlx_array_dtype(iq);
    if (q_len <= 0 or t_kv <= 0 or ih <= 0 or ihd < 8 or @rem(ihd, 8) != 0) return null;
    if (hd + ihd > k_stride) return null;
    if (dt != mlx.mlx_array_dtype(k_cache)) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;

    const iqc = try ensureContig(iq, s);
    defer _ = mlx.mlx_array_free(iqc);
    var iwf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(iwf);
    if (mlx.mlx_array_dtype(iw) != .float32) {
        try mlx.check(mlx.mlx_astype(&iwf, iw, .float32, s));
    } else {
        _ = mlx.mlx_array_set(&iwf, iw);
    }
    const iwc = try ensureContig(iwf, s);
    defer _ = mlx.mlx_array_free(iwc);
    const kc = try ensureContig(k_cache, s);
    defer _ = mlx.mlx_array_free(kc);

    const pvals = [_]i32{ @intCast(past), @intCast(t_kv) };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(p_arr);

    // M5/M6 NAX fast path: loads MQA k_cache once across all IH heads using BF16/F16 tensor ops.
    if (device.naxAvailable() and (dt == .bfloat16 or dt == .float16) and
        @rem(ihd, 32) == 0 and ihd <= 128 and @rem(hd, 4) == 0 and @rem(k_stride, 4) == 0)
    {
        if (dsa_idx_nax_kernel == null) {
            const ins = [_][*:0]const u8{ "iq", "iw", "k_cache", "params" };
            const outs = [_][*:0]const u8{"neg_scores"};
            dsa_idx_nax_kernel = try makeKernel("mlxserve_nemochonk_dsa_indexer_nax", &ins, &outs, DSA_INDEXER_SCORE_NAX_SOURCE, NAX_HEADER_SOURCE);
        }
        const bm: c_int = 64;
        const bn: c_int = 64;
        const dk: c_int = 32;
        const tgn: c_int = @divExact(bm, 16) * @divExact(bn, 32) * 32;
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const o_sh = [_]c_int{ q_len, t_kv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_sh, 2, .float32));
        const gx = @divTrunc(t_kv + bn - 1, bn) * tgn;
        const gy = @divTrunc(q_len + bm - 1, bm);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tgn, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        inline for (.{
            .{ "IH", ih },
            .{ "IHD", ihd },
            .{ "HD", hd },
            .{ "K_STRIDE", k_stride },
            .{ "BM", bm },
            .{ "BN", bn },
            .{ "DK", dk },
        }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
        var outs: [1]Array = undefined;
        try runKernel(dsa_idx_nax_kernel.?, cfg, &.{ iqc, iwc, kc, p_arr }, s, &outs);
        return outs[0];
    }

    if (dsa_idx_kernel == null) {
        const ins = [_][*:0]const u8{ "iq", "iw", "k_cache", "params" };
        const outs = [_][*:0]const u8{"neg_scores"};
        dsa_idx_kernel = try makeKernel("mlxserve_nemochonk_dsa_indexer", &ins, &outs, DSA_INDEXER_SCORE_SOURCE, SIMDGROUP_MATRIX_HEADER);
    }

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const o_sh = [_]c_int{ q_len, t_kv };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_sh, 2, .float32));
    const gx = @divTrunc(t_kv + 31, 32) * 128;
    const gy = @divTrunc(q_len + 31, 32);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, gy, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{
        .{ "IH", ih },
        .{ "IHD", ihd },
        .{ "HD", hd },
        .{ "K_STRIDE", k_stride },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));

    var outs: [1]Array = undefined;
    try runKernel(dsa_idx_kernel.?, cfg, &.{ iqc, iwc, kc, p_arr }, s, &outs);
    return outs[0];
}

/// Exact O(N) 8-banked radix top-k selection on negated DSA scores `[Q, T_KV]` (f32), returning `[Q, topk]` int32
/// indices in ascending order with causal `-1` padding for rows with fewer than `topk` valid keys.
pub fn dsaTopKSelect(
    s: Stream,
    neg_scores: Array, // [Q, T_KV] f32
    past: c_int,
    topk: c_int,
) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const sh = mlx.getShape(neg_scores);
    if (sh.len != 2) return null;
    const q_len = sh[0];
    const t_kv = sh[1];
    if (q_len <= 0 or t_kv <= 0 or topk <= 0) return null;
    if (mlx.mlx_array_dtype(neg_scores) != .float32) return null;

    if (dsa_topk_kernel == null) {
        const ins = [_][*:0]const u8{ "neg_scores", "params" };
        const outs = [_][*:0]const u8{"out"};
        dsa_topk_kernel = try makeKernel("mlxserve_nemochonk_dsa_topk_select", &ins, &outs, DSA_TOPK_SELECT_SOURCE, "");
    }

    const nsc = try ensureContig(neg_scores, s);
    defer _ = mlx.mlx_array_free(nsc);
    const pvals = [_]i32{ @intCast(past), @intCast(t_kv) };
    const p_arr = mlx.mlx_array_new_data(&pvals, &[_]c_int{2}, 1, .int32);
    defer _ = mlx.mlx_array_free(p_arr);

    const tg: c_int = 256;
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const o_sh = [_]c_int{ q_len, topk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &o_sh, 2, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, q_len, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TG", tg));

    var outs: [1]Array = undefined;
    try runKernel(dsa_topk_kernel.?, cfg, &.{ nsc, p_arr }, s, &outs);
    return outs[0];
}

/// M5/M6 NAX Flash Sparse MQA attention for prefill (`S >= 16, HD == 256, H % 16 == 0, bf16/f16`).
pub fn sparseMqaNaxAttn(
    s: Stream,
    q: Array, // [S, H, HD]
    k_cache: Array, // [T_KV, K_STRIDE]
    v_cache: Array, // [T_KV, HD]
    indices: Array, // [S, TOPK] int32
    scale: f32,
) !?Array {
    if (!mlx.streamIsGpu(s) or !device.naxAvailable()) return null;
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(k_cache);
    const ish = mlx.getShape(indices);
    if (qsh.len != 3 or ksh.len != 2 or ish.len != 2) return null;
    const seq = qsh[0];
    const h = qsh[1];
    const hd = qsh[2];
    const k_stride = ksh[1];
    const topk = ish[1];
    const dt = mlx.mlx_array_dtype(q);
    if (seq < 16 or hd != 256 or h <= 0 or @rem(h, 16) != 0 or @rem(k_stride, 4) != 0 or topk <= 0) return null;
    if (dt != .bfloat16 and dt != .float16) return null;
    if (mlx.mlx_array_dtype(k_cache) != dt or mlx.mlx_array_dtype(v_cache) != dt) return null;

    if (sparse_mqa_nax_kernel == null) {
        const ins = [_][*:0]const u8{ "q", "k_cache", "v_cache", "indices", "scale_arr" };
        const outs = [_][*:0]const u8{"out"};
        sparse_mqa_nax_kernel = try makeKernel("mlxserve_nemochonk_sparse_mqa_nax", &ins, &outs, SPARSE_MQA_NAX_SOURCE, NAX_HEADER_SOURCE);
    }

    const qc = try ensureContig(q, s);
    defer _ = mlx.mlx_array_free(qc);
    const kc = try ensureContig(k_cache, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try ensureContig(v_cache, s);
    defer _ = mlx.mlx_array_free(vc);
    const ic = try ensureContig(indices, s);
    defer _ = mlx.mlx_array_free(ic);
    const sc_arr = mlx.mlx_array_new_data(&scale, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc_arr);

    const n_hg: c_int = @divExact(h, 16);
    const hgn: c_int = if (@rem(n_hg, 2) == 0) 2 else 1;
    const tg: c_int = 4 * hgn * 32;
    const gx: c_int = @divExact(n_hg, hgn) * tg;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, qsh.ptr, 3, dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, gx, seq, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{
        .{ "H", h },
        .{ "HD", hd },
        .{ "K_STRIDE", k_stride },
        .{ "TOPK", topk },
        .{ "HGN", hgn },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));

    var outs: [1]Array = undefined;
    try runKernel(sparse_mqa_nax_kernel.?, cfg, &.{ qc, kc, vc, ic, sc_arr }, s, &outs);
    return outs[0];
}

// ── 3. Split-K Shared-KV Sparse MQA Attention for Small-S Long-Context Decode ──

pub fn sparseMqaSplitAttn(
    s: Stream,
    q: Array, // [S, H, HD]
    k_cache: Array, // [T, K_STRIDE]
    v_cache: Array, // [T, HD]
    indices: Array, // [S, TOPK] int32
    scale: f32,
) !?Array {
    if (!mlx.streamIsGpu(s)) return null;
    const qsh = mlx.getShape(q);
    const ksh = mlx.getShape(k_cache);
    const ish = mlx.getShape(indices);
    if (qsh.len != 3 or ksh.len != 2 or ish.len != 2) return null;
    const seq = qsh[0];
    const h = qsh[1];
    const hd = qsh[2];
    const k_stride = ksh[1];
    const topk = ish[1];
    const dt = mlx.mlx_array_dtype(q);
    if (seq < 1 or seq > 8 or topk < 256 or h <= 0 or hd < 32 or hd > 256 or @rem(hd, 32) != 0) return null;
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return null;

    const splits: c_int = if (topk >= 1024) 16 else 8;
    const nsg: c_int = if (h >= 24) 16 else if (h >= 8) 8 else 4;
    const h_per_sg: c_int = @divTrunc(h + nsg - 1, nsg);

    if (sparse_split_kernel == null) {
        const ins = [_][*:0]const u8{ "q", "k_cache", "v_cache", "indices", "scale_arr" };
        const outs = [_][*:0]const u8{ "out_part", "m_part", "l_part" };
        sparse_split_kernel = try makeKernel("mlxserve_nemochonk_sparse_mqa_split", &ins, &outs, SPARSE_MQA_SPLIT_SOURCE, "");
    }

    const qc = try ensureContig(q, s);
    defer _ = mlx.mlx_array_free(qc);
    const kc = try ensureContig(k_cache, s);
    defer _ = mlx.mlx_array_free(kc);
    const vc = try ensureContig(v_cache, s);
    defer _ = mlx.mlx_array_free(vc);
    const ic = try ensureContig(indices, s);
    defer _ = mlx.mlx_array_free(ic);
    const sc_arr = mlx.mlx_array_new_data(&scale, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(sc_arr);

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const op_sh = [_]c_int{ seq, splits, h, hd };
    const ml_sh = [_]c_int{ seq, splits, h };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &op_sh, 4, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ml_sh, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &ml_sh, 3, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, nsg * 32, splits, seq));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, nsg * 32, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{
        .{ "H", h },
        .{ "HD", hd },
        .{ "K_STRIDE", k_stride },
        .{ "TOPK", topk },
        .{ "SPLITS", splits },
        .{ "NSG", nsg },
        .{ "H_PER_SG", h_per_sg },
    }) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));

    var parts: [3]Array = undefined;
    try runKernel(sparse_split_kernel.?, cfg, &.{ qc, kc, vc, ic, sc_arr }, s, &parts);
    defer {
        _ = mlx.mlx_array_free(parts[0]);
        _ = mlx.mlx_array_free(parts[1]);
        _ = mlx.mlx_array_free(parts[2]);
    }

    // Exact FlashDecoding log-sum-exp merge over `splits` (axis 1).
    var m_max = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m_max);
    try mlx.check(mlx.mlx_max_axis(&m_max, parts[1], 1, true, s)); // [S, 1, H]
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, parts[1], m_max, s));
    // Guard -inf - (-inf) -> NaN when all splits are masked.
    var is_neg_inf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(is_neg_inf);
    const neg_inf = mlx.mlx_array_new_float(-std.math.inf(f32));
    defer _ = mlx.mlx_array_free(neg_inf);
    try mlx.check(mlx.mlx_equal(&is_neg_inf, parts[1], neg_inf, s));
    var safe_diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_diff);
    try mlx.check(mlx.mlx_where(&safe_diff, is_neg_inf, neg_inf, diff, s));
    var corr = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(corr);
    try mlx.check(mlx.mlx_exp(&corr, safe_diff, s)); // [S, SPLITS, H]
    var l_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l_scaled);
    try mlx.check(mlx.mlx_multiply(&l_scaled, parts[2], corr, s));
    var l_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(l_sum);
    try mlx.check(mlx.mlx_sum_axis(&l_sum, l_scaled, 1, false, s)); // [S, H]

    var corr4 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(corr4);
    try mlx.check(mlx.mlx_reshape(&corr4, corr, &[_]c_int{ seq, splits, h, 1 }, 4, s));
    var o_scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o_scaled);
    try mlx.check(mlx.mlx_multiply(&o_scaled, parts[0], corr4, s));
    var o_sum = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(o_sum);
    try mlx.check(mlx.mlx_sum_axis(&o_sum, o_scaled, 1, false, s)); // [S, H, HD]

    const zero_f = mlx.mlx_array_new_float(0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    const one_f = mlx.mlx_array_new_float(1.0);
    defer _ = mlx.mlx_array_free(one_f);
    var pos_l = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pos_l);
    try mlx.check(mlx.mlx_greater(&pos_l, l_sum, zero_f, s));
    var safe_l = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_l);
    try mlx.check(mlx.mlx_where(&safe_l, pos_l, l_sum, one_f, s));
    var safe_l3 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(safe_l3);
    try mlx.check(mlx.mlx_reshape(&safe_l3, safe_l, &[_]c_int{ seq, h, 1 }, 3, s));
    var out_f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f);
    try mlx.check(mlx.mlx_divide(&out_f, o_sum, safe_l3, s));
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, out_f, dt, s));
    return out;
}

pub const RouterTopkOut = struct { inds: Array, weights: Array };

/// Fused GPU MoE router sigmoid + bias + top-k selection + renormalization.
/// Returns contiguous `inds` `[R, TOPK]` (`uint32`) and `weights` `[R, TOPK]` (`float32`), or null for CPU/fallback.
pub fn moeRouterTopk(
    s: Stream,
    logits: Array,
    biases: Array,
    topk: c_int,
    routed_scale: f32,
    logit_space: bool,
) !?RouterTopkOut {
    if (!mlx.streamIsGpu(s)) return null;
    if (mlx.mlx_array_dtype(logits) != .float32) return null;
    const sh = mlx.getShape(logits);
    if (sh.len != 2) return null;
    const rows = sh[0];
    const e = sh[1];
    if (rows <= 0 or e <= 0 or e > 1024 or topk <= 0 or topk > 16 or topk > e) return null;
    const has_bias = biases.ctx != null;
    if (has_bias and mlx.mlx_array_dtype(biases) != .float32) return null;

    if (router_topk_kernel == null) {
        const ins = [_][*:0]const u8{ "logits", "biases", "params" };
        const outs = [_][*:0]const u8{ "inds", "weights" };
        router_topk_kernel = try makeKernel("mlxserve_nemochonk_moe_router_topk", &ins, &outs, MOE_ROUTER_TOPK_SOURCE, "");
    }
    const lc = try ensureContig(logits, s);
    defer _ = mlx.mlx_array_free(lc);
    var bc: Array = .{};
    defer if (bc.ctx != null) {
        _ = mlx.mlx_array_free(bc);
    };
    if (has_bias) bc = try ensureContig(biases, s);
    const p_arr = mlx.mlx_array_new_data(&routed_scale, &[_]c_int{1}, 1, .float32);
    defer _ = mlx.mlx_array_free(p_arr);
    const bias_arg = if (has_bias) bc else p_arr;

    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 128, rows, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 128, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, topk }, 2, .uint32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ rows, topk }, 2, .float32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "E", e));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "TOPK", topk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "HAS_BIAS", @intFromBool(has_bias)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "LOGIT_SPACE", @intFromBool(logit_space)));

    var out: [2]Array = undefined;
    try runKernel(router_topk_kernel.?, cfg, &.{ lc, bias_arg, p_arr }, s, &out);
    return .{ .inds = out[0], .weights = out[1] };
}

// ── Parity Tests ──

fn maxAbsDiff(a: Array, b: Array, s: Stream) !f32 {
    var af = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(af);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&af, a, .float32, s));
    try mlx.check(mlx.mlx_astype(&bf, b, .float32, s));
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, af, bf, s));
    var absd = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(absd);
    try mlx.check(mlx.mlx_abs(&absd, diff, s));
    var mx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, absd, false, s));
    try mlx.check(mlx.mlx_array_eval(mx));
    var val: f32 = 0;
    try mlx.check(mlx.mlx_array_item_float32(&val, mx));
    return val;
}

fn randArray(rnd: std.Random, sh: []const c_int, dt: mlx.mlx_dtype, lo: f32, hi: f32, s: Stream) !Array {
    var n: usize = 1;
    for (sh) |d| n *= @intCast(d);
    const buf = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(buf);
    for (buf) |*v| v.* = lo + rnd.float(f32) * (hi - lo);
    const fa = mlx.mlx_array_new_data(buf.ptr, sh.ptr, @intCast(sh.len), .float32);
    if (dt == .float32) return fa;
    defer _ = mlx.mlx_array_free(fa);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, fa, dt, s));
    try mlx.check(mlx.mlx_array_eval(out));
    return out;
}

test "nemochonk prefill_kernels: WY GDP matches sequential recurrence on Nano shapes and odd tails" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const nk = @import("kernels.zig");
    var prng = std.Random.DefaultPrng.init(0x5a17_95b0);
    const rnd = prng.random();

    for ([_]c_int{ 64, 137 }) |seq| {
        for ([_]bool{ false, true }) |has_lb| {
            const q = try randArray(rnd, &.{ 1, seq, 4, 128 }, .bfloat16, -1.5, 1.5, s);
            defer _ = mlx.mlx_array_free(q);
            const k = try randArray(rnd, &.{ 1, seq, 4, 3, 128 }, .bfloat16, -1.5, 1.5, s);
            defer _ = mlx.mlx_array_free(k);
            const v = try randArray(rnd, &.{ 1, seq, 4, 3, 64 }, .bfloat16, -1.5, 1.5, s);
            defer _ = mlx.mlx_array_free(v);
            const dec = try randArray(rnd, &.{ 1, seq, 4 }, .bfloat16, -2.0, 2.0, s);
            defer _ = mlx.mlx_array_free(dec);
            const bet = try randArray(rnd, &.{ 1, seq, 4, 3 }, .bfloat16, -2.0, 2.0, s);
            defer _ = mlx.mlx_array_free(bet);
            const a_log = try randArray(rnd, &.{4}, .float32, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(a_log);
            const dt_bias = try randArray(rnd, &.{4}, .float32, -1.0, 1.0, s);
            defer _ = mlx.mlx_array_free(dt_bias);
            const st_in = try randArray(rnd, &.{ 1, 4, 64, 128 }, .float32, -0.5, 0.5, s);
            defer _ = mlx.mlx_array_free(st_in);

            const wy = (try gdpWyPrefill(s, q, k, v, dec, bet, a_log, dt_bias, st_in, has_lb, -20.0)).?;
            defer {
                _ = mlx.mlx_array_free(wy.o);
                _ = mlx.mlx_array_free(wy.state);
            }
            const ref = try nk.gdpRecurrenceSequential(s, .{
                .q = q,
                .k = k,
                .v = v,
                .decay = dec,
                .beta_logits = bet,
                .a_log = a_log,
                .dt_bias = dt_bias,
                .state_in = st_in,
                .has_lower_bound = has_lb,
                .lower_bound = -20.0,
            }, 1, seq, 4, 128, 3, 64, .bfloat16);
            defer {
                _ = mlx.mlx_array_free(ref.o);
                _ = mlx.mlx_array_free(ref.state);
            }

            const o_diff = try maxAbsDiff(wy.o, ref.o, s);
            const st_diff = try maxAbsDiff(wy.state, ref.state, s);
            try std.testing.expect(o_diff < 1e-2);
            try std.testing.expect(st_diff < 1e-3);
        }
    }
}

test "nemochonk prefill_kernels: WY GDP multi-chunk long sequence is repeatable and matches sequential" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const nk = @import("kernels.zig");
    var prng = std.Random.DefaultPrng.init(0x5a17_0006);
    const rnd = prng.random();

    const seq: c_int = 512;
    const h: c_int = 4;
    const q = try randArray(rnd, &.{ 1, seq, h, 128 }, .bfloat16, -1.5, 1.5, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try randArray(rnd, &.{ 1, seq, h, 3, 128 }, .bfloat16, -1.5, 1.5, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try randArray(rnd, &.{ 1, seq, h, 3, 64 }, .bfloat16, -1.5, 1.5, s);
    defer _ = mlx.mlx_array_free(v);
    const dec = try randArray(rnd, &.{ 1, seq, h }, .bfloat16, -2.0, 2.0, s);
    defer _ = mlx.mlx_array_free(dec);
    const bet = try randArray(rnd, &.{ 1, seq, h, 3 }, .bfloat16, -2.0, 2.0, s);
    defer _ = mlx.mlx_array_free(bet);
    const a_log = try randArray(rnd, &.{h}, .float32, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(a_log);
    const dt_bias = try randArray(rnd, &.{h}, .float32, -1.0, 1.0, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const st_in = try randArray(rnd, &.{ 1, h, 64, 128 }, .float32, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(st_in);

    const ref = try nk.gdpRecurrenceSequential(s, .{
        .q = q,
        .k = k,
        .v = v,
        .decay = dec,
        .beta_logits = bet,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .state_in = st_in,
        .has_lower_bound = true,
        .lower_bound = -20.0,
    }, 1, seq, h, 128, 3, 64, .bfloat16);
    defer {
        _ = mlx.mlx_array_free(ref.o);
        _ = mlx.mlx_array_free(ref.state);
    }

    const wy0 = (try gdpWyPrefill(s, q, k, v, dec, bet, a_log, dt_bias, st_in, true, -20.0)).?;
    defer {
        _ = mlx.mlx_array_free(wy0.o);
        _ = mlx.mlx_array_free(wy0.state);
    }
    try std.testing.expect((try maxAbsDiff(wy0.o, ref.o, s)) < 1e-2);
    try std.testing.expect((try maxAbsDiff(wy0.state, ref.state, s)) < 1e-3);

    // Repeat to catch Apple7/Apple8 threadgroup scratch visibility races across chunks.
    for (0..3) |_| {
        const wy = (try gdpWyPrefill(s, q, k, v, dec, bet, a_log, dt_bias, st_in, true, -20.0)).?;
        defer {
            _ = mlx.mlx_array_free(wy.o);
            _ = mlx.mlx_array_free(wy.state);
        }
        try std.testing.expectEqual(@as(f32, 0.0), try maxAbsDiff(wy.o, wy0.o, s));
        try std.testing.expectEqual(@as(f32, 0.0), try maxAbsDiff(wy.state, wy0.state, s));
    }
}

test "nemochonk prefill_kernels: fused DSA indexer and split-K sparse MQA match exact references" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var prng = std.Random.DefaultPrng.init(0x95b1_c0de);
    const rnd = prng.random();

    // 1. DSA indexer scoring parity (non-multiple-of-32 Q and T_KV, causal mask + future skip)
    {
        const q_len: c_int = 37;
        const t_kv: c_int = 113;
        const ih: c_int = 4;
        const ihd: c_int = 128;
        const hd: c_int = 256;
        const past: c_int = 50;
        const iq = try randArray(rnd, &.{ q_len, ih, ihd }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(iq);
        const iw = try randArray(rnd, &.{ q_len, ih }, .float32, 0.1, 1.5, s);
        defer _ = mlx.mlx_array_free(iw);
        const kc = try randArray(rnd, &.{ t_kv, hd + ihd }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(kc);

        const got = (try dsaIndexerNegScores(s, iq, iw, kc, hd, past)).?;
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));

        // Exact MLX reference
        var ik = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik);
        try mlx.check(mlx.mlx_slice(&ik, kc, &[_]c_int{ 0, hd }, 2, &[_]c_int{ t_kv, hd + ihd }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ik_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_f);
        try mlx.check(mlx.mlx_astype(&ik_f, ik, .float32, s));
        var ik_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_t);
        try mlx.check(mlx.mlx_transpose(&ik_t, ik_f, s));
        var iq_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iq_f);
        try mlx.check(mlx.mlx_astype(&iq_f, iq, .float32, s));
        var dots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dots);
        try mlx.check(mlx.mlx_matmul(&dots, iq_f, ik_t, s));
        const zf = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zf);
        var rel = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rel);
        try mlx.check(mlx.mlx_maximum(&rel, dots, zf, s));
        var iw3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iw3);
        try mlx.check(mlx.mlx_reshape(&iw3, iw, &[_]c_int{ q_len, ih, 1 }, 3, s));
        var wtd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wtd);
        try mlx.check(mlx.mlx_multiply(&wtd, rel, iw3, s));
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_sum_axis(&sc, wtd, 1, false, s));
        try mlx.check(mlx.mlx_array_eval(sc));

        const got_ptr = mlx.mlx_array_data_float32(got).?;
        const ref_ptr = mlx.mlx_array_data_float32(sc).?;
        var worst: f32 = 0;
        for (0..@intCast(q_len)) |qi| for (0..@intCast(t_kv)) |ki| {
            const idx = qi * @as(usize, @intCast(t_kv)) + ki;
            if (ki > @as(usize, @intCast(past)) + qi) {
                try std.testing.expect(std.math.isPositiveInf(got_ptr[idx]));
            } else {
                const d = @abs(got_ptr[idx] - (-ref_ptr[idx]));
                if (d > worst) worst = d;
            }
        };
        try std.testing.expect(worst < 1e-4);
    }

    // 2. Split-K sparse MQA parity vs CPU fallback (S=2, H=16, HD=256, TOPK=320 with -1 masks)
    {
        const nk = @import("kernels.zig");
        const q = try randArray(rnd, &.{ 2, 16, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(q);
        const kc = try randArray(rnd, &.{ 400, 384 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try randArray(rnd, &.{ 400, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(vc);
        var idx_buf: [2 * 320]i32 = undefined;
        for (0..2) |r| for (0..320) |k| {
            idx_buf[r * 320 + k] = if (k < 290) @intCast((k + r * 37) % 400) else -1;
        };
        const inds = mlx.mlx_array_new_data(&idx_buf, &.{ 2, 320 }, 2, .int32);
        defer _ = mlx.mlx_array_free(inds);

        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        const got = (try sparseMqaSplitAttn(s, q, kc, vc, inds, scale)).?;
        defer _ = mlx.mlx_array_free(got);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        const ref = try nk.sparseMqaAttn(cpu, q, kc, vc, inds, scale);
        defer _ = mlx.mlx_array_free(ref);
        const diff = try maxAbsDiff(got, ref, s);
        try std.testing.expect(diff < 2e-2);
    }

    // 3. Fused MoE router top-k parity vs MLX argsort reference (score-space and logit-space)
    for ([_]bool{ false, true }) |logit_sp| {
        const logits = try randArray(rnd, &.{ 5, 512 }, .float32, -3.0, 3.0, s);
        defer _ = mlx.mlx_array_free(logits);
        const biases = try randArray(rnd, &.{512}, .float32, -0.5, 0.5, s);
        defer _ = mlx.mlx_array_free(biases);
        const got = (try moeRouterTopk(s, logits, biases, 10, 3.16, logit_sp)).?;
        defer _ = mlx.mlx_array_free(got.inds);
        defer _ = mlx.mlx_array_free(got.weights);
        try mlx.check(mlx.mlx_array_eval(got.inds));
        try mlx.check(mlx.mlx_array_eval(got.weights));

        var scores = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scores);
        try mlx.check(mlx.mlx_sigmoid(&scores, logits, s));
        var keys = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(keys);
        try mlx.check(mlx.mlx_add(&keys, if (logit_sp) logits else scores, biases, s));
        var nk = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nk);
        try mlx.check(mlx.mlx_negative(&nk, keys, s));
        var se = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(se);
        try mlx.check(mlx.mlx_argsort_axis(&se, nk, -1, s));
        var ri = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ri);
        try mlx.check(mlx.mlx_slice(&ri, se, &[_]c_int{ 0, 0 }, 2, &[_]c_int{ 5, 10 }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ts = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ts);
        try mlx.check(mlx.mlx_take_along_axis(&ts, scores, ri, -1, s));
        var dn = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dn);
        try mlx.check(mlx.mlx_sum_axis(&dn, ts, -1, true, s));
        var nw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nw);
        try mlx.check(mlx.mlx_divide(&nw, ts, dn, s));
        const rs_a = mlx.mlx_array_new_float(3.16);
        defer _ = mlx.mlx_array_free(rs_a);
        var rw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rw);
        try mlx.check(mlx.mlx_multiply(&rw, nw, rs_a, s));
        var ri_c = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ri_c);
        try mlx.check(mlx.mlx_contiguous(&ri_c, ri, false, s));
        try mlx.check(mlx.mlx_array_eval(ri_c));
        try mlx.check(mlx.mlx_array_eval(rw));

        const gi = mlx.mlx_array_data_uint32(got.inds).?;
        const ref_i = mlx.mlx_array_data_uint32(ri_c).?;
        const gw = mlx.mlx_array_data_float32(got.weights).?;
        const ref_w = mlx.mlx_array_data_float32(rw).?;
        for (0..50) |idx| {
            try std.testing.expectEqual(ref_i[idx], gi[idx]);
            try std.testing.expect(@abs(ref_w[idx] - gw[idx]) < 1e-5);
        }
    }
}

test "nemochonk prefill_kernels: Flash 422B widths (H_gdp=40, IH=8, H=32 NSG=16) match references" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const nk = @import("kernels.zig");
    var prng = std.Random.DefaultPrng.init(0x422b_f1a5);
    const rnd = prng.random();

    // 1. WY GDP with Flash H=40, DK=128, DV=64, NH=3, lower_bound=-20.0, odd tail SEQ=70
    {
        const seq: c_int = 70;
        const h: c_int = 40;
        const q = try randArray(rnd, &.{ 1, seq, h, 128 }, .bfloat16, -1.5, 1.5, s);
        defer _ = mlx.mlx_array_free(q);
        const k = try randArray(rnd, &.{ 1, seq, h, 3, 128 }, .bfloat16, -1.5, 1.5, s);
        defer _ = mlx.mlx_array_free(k);
        const v = try randArray(rnd, &.{ 1, seq, h, 3, 64 }, .bfloat16, -1.5, 1.5, s);
        defer _ = mlx.mlx_array_free(v);
        const dec = try randArray(rnd, &.{ 1, seq, h }, .bfloat16, -2.0, 2.0, s);
        defer _ = mlx.mlx_array_free(dec);
        const bet = try randArray(rnd, &.{ 1, seq, h, 3 }, .bfloat16, -2.0, 2.0, s);
        defer _ = mlx.mlx_array_free(bet);
        const a_log = try randArray(rnd, &.{h}, .float32, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArray(rnd, &.{h}, .float32, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const st_in = try randArray(rnd, &.{ 1, h, 64, 128 }, .float32, -0.5, 0.5, s);
        defer _ = mlx.mlx_array_free(st_in);

        const wy = (try gdpWyPrefill(s, q, k, v, dec, bet, a_log, dt_bias, st_in, true, -20.0)).?;
        defer {
            _ = mlx.mlx_array_free(wy.o);
            _ = mlx.mlx_array_free(wy.state);
        }
        const ref = try nk.gdpRecurrenceSequential(s, .{
            .q = q,
            .k = k,
            .v = v,
            .decay = dec,
            .beta_logits = bet,
            .a_log = a_log,
            .dt_bias = dt_bias,
            .state_in = st_in,
            .has_lower_bound = true,
            .lower_bound = -20.0,
        }, 1, seq, h, 128, 3, 64, .bfloat16);
        defer {
            _ = mlx.mlx_array_free(ref.o);
            _ = mlx.mlx_array_free(ref.state);
        }
        try std.testing.expect((try maxAbsDiff(wy.o, ref.o, s)) < 1e-2);
        try std.testing.expect((try maxAbsDiff(wy.state, ref.state, s)) < 1e-3);
    }

    // 2. DSA indexer with Flash IH=8, IHD=128 across two runtime Q sizes (5 and 35)
    for ([_]c_int{ 5, 35 }) |q_len| {
        const t_kv: c_int = 97;
        const ih: c_int = 8;
        const ihd: c_int = 128;
        const hd: c_int = 256;
        const past: c_int = 40;
        const iq = try randArray(rnd, &.{ q_len, ih, ihd }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(iq);
        const iw = try randArray(rnd, &.{ q_len, ih }, .float32, 0.1, 1.5, s);
        defer _ = mlx.mlx_array_free(iw);
        const kc = try randArray(rnd, &.{ t_kv, hd + ihd }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(kc);

        const got = (try dsaIndexerNegScores(s, iq, iw, kc, hd, past)).?;
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));

        var ik = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik);
        try mlx.check(mlx.mlx_slice(&ik, kc, &[_]c_int{ 0, hd }, 2, &[_]c_int{ t_kv, hd + ihd }, 2, &[_]c_int{ 1, 1 }, 2, s));
        var ik_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_f);
        try mlx.check(mlx.mlx_astype(&ik_f, ik, .float32, s));
        var ik_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ik_t);
        try mlx.check(mlx.mlx_transpose(&ik_t, ik_f, s));
        var iq_f = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iq_f);
        try mlx.check(mlx.mlx_astype(&iq_f, iq, .float32, s));
        var dots = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dots);
        try mlx.check(mlx.mlx_matmul(&dots, iq_f, ik_t, s));
        const zf = mlx.mlx_array_new_float(0.0);
        defer _ = mlx.mlx_array_free(zf);
        var rel = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rel);
        try mlx.check(mlx.mlx_maximum(&rel, dots, zf, s));
        var iw3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(iw3);
        try mlx.check(mlx.mlx_reshape(&iw3, iw, &[_]c_int{ q_len, ih, 1 }, 3, s));
        var wtd = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wtd);
        try mlx.check(mlx.mlx_multiply(&wtd, rel, iw3, s));
        var sc = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sc);
        try mlx.check(mlx.mlx_sum_axis(&sc, wtd, 1, false, s));
        try mlx.check(mlx.mlx_array_eval(sc));

        const got_ptr = mlx.mlx_array_data_float32(got).?;
        const ref_ptr = mlx.mlx_array_data_float32(sc).?;
        var worst: f32 = 0;
        for (0..@intCast(q_len)) |qi| for (0..@intCast(t_kv)) |ki| {
            const idx = qi * @as(usize, @intCast(t_kv)) + ki;
            if (ki > @as(usize, @intCast(past)) + qi) {
                try std.testing.expect(std.math.isPositiveInf(got_ptr[idx]));
            } else {
                const d = @abs(got_ptr[idx] - (-ref_ptr[idx]));
                if (d > worst) worst = d;
            }
        };
        try std.testing.expect(worst < 1e-4);
    }

    // 3. Sparse MQA (standard + split-K) with Flash H=32, HD=256 (NSG=16) vs CPU reference
    {
        const q = try randArray(rnd, &.{ 2, 32, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(q);
        const kc = try randArray(rnd, &.{ 400, 384 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try randArray(rnd, &.{ 400, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(vc);
        var idx_buf: [2 * 320]i32 = undefined;
        for (0..2) |r| for (0..320) |k| {
            idx_buf[r * 320 + k] = if (k < 290) @intCast((k + r * 37) % 400) else -1;
        };
        const inds = mlx.mlx_array_new_data(&idx_buf, &.{ 2, 320 }, 2, .int32);
        defer _ = mlx.mlx_array_free(inds);

        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        const got_split = (try sparseMqaSplitAttn(s, q, kc, vc, inds, scale)).?;
        defer _ = mlx.mlx_array_free(got_split);
        const got_full = try nk.sparseMqaAttn(s, q, kc, vc, inds, scale);
        defer _ = mlx.mlx_array_free(got_full);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        const ref = try nk.sparseMqaAttn(cpu, q, kc, vc, inds, scale);
        defer _ = mlx.mlx_array_free(ref);
        try std.testing.expect((try maxAbsDiff(got_split, ref, s)) < 2e-2);
        try std.testing.expect((try maxAbsDiff(got_full, ref, s)) < 2e-2);
    }

    // 4. Exact O(N) radix top-k selector (causal n_valid < topk, ties, general n_valid > topk)
    {
        const q_len: usize = 6;
        const t_kv: usize = 512;
        const topk: usize = 64;
        const past: c_int = 61;
        var ns_buf: [q_len * t_kv]f32 = undefined;
        for (0..q_len) |qi| {
            const max_kv = @as(usize, @intCast(past)) + qi;
            for (0..t_kv) |ki| {
                const idx = qi * t_kv + ki;
                if (ki > max_kv) {
                    ns_buf[idx] = std.math.inf(f32);
                } else if (qi == 4 and ki < 20) {
                    ns_buf[idx] = -0.5;
                } else {
                    ns_buf[idx] = -(rnd.float(f32) * 10.0 - 2.0);
                }
            }
        }
        const ns_arr = mlx.mlx_array_new_data(&ns_buf, &.{ @intCast(q_len), @intCast(t_kv) }, 2, .float32);
        defer _ = mlx.mlx_array_free(ns_arr);
        const got = (try dsaTopKSelect(s, ns_arr, past, @intCast(topk))).?;
        defer _ = mlx.mlx_array_free(got);
        try mlx.check(mlx.mlx_array_eval(got));
        const gp = mlx.mlx_array_data_int32(got).?;

        for (0..q_len) |qi| {
            const n_valid = @min(t_kv, @as(usize, @intCast(past)) + qi + 1);
            if (n_valid <= topk) {
                for (0..topk) |j| {
                    const want: i32 = if (j < n_valid) @intCast(j) else -1;
                    try std.testing.expectEqual(want, gp[qi * topk + j]);
                }
            } else {
                var ref_scores: [t_kv]f32 = undefined;
                for (0..n_valid) |ki| ref_scores[ki] = -ns_buf[qi * t_kv + ki];
                std.mem.sort(f32, ref_scores[0..n_valid], {}, std.sort.desc(f32));
                const kth = ref_scores[topk - 1];
                var prev: i32 = -1;
                var gt_cnt: usize = 0;
                for (0..topk) |j| {
                    const idx = gp[qi * topk + j];
                    try std.testing.expect(idx > prev and idx < @as(i32, @intCast(n_valid)));
                    prev = idx;
                    const sc = -ns_buf[qi * t_kv + @as(usize, @intCast(idx))];
                    try std.testing.expect(sc >= kth);
                    if (sc > kth) gt_cnt += 1;
                }
                var ref_gt: usize = 0;
                for (0..n_valid) |ki| if (-ns_buf[qi * t_kv + ki] > kth) {
                    ref_gt += 1;
                };
                try std.testing.expectEqual(ref_gt, gt_cnt);
            }
        }
    }

    // 5. NAX Flash Sparse MQA attention (S=20, H=32, HD=256, TOPK=320 with masked -1 tail) vs CPU reference
    if (device.naxAvailable()) {
        const seq_n: c_int = 20;
        const q = try randArray(rnd, &.{ seq_n, 32, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(q);
        const kc = try randArray(rnd, &.{ 400, 384 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(kc);
        const vc = try randArray(rnd, &.{ 400, 256 }, .bfloat16, -1.0, 1.0, s);
        defer _ = mlx.mlx_array_free(vc);
        var idx_buf: [20 * 320]i32 = undefined;
        for (0..20) |r| {
            const live: usize = if (r == 0) 1 else if (r == 1) 17 else 290;
            for (0..320) |k| {
                idx_buf[r * 320 + k] = if (k < live) @intCast((k + r * 19) % 400) else -1;
            }
        }
        const inds = mlx.mlx_array_new_data(&idx_buf, &.{ seq_n, 320 }, 2, .int32);
        defer _ = mlx.mlx_array_free(inds);
        const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
        const got_nax = (try sparseMqaNaxAttn(s, q, kc, vc, inds, scale)).?;
        defer _ = mlx.mlx_array_free(got_nax);
        const cpu = mlx.mlx_default_cpu_stream_new();
        defer _ = mlx.mlx_stream_free(cpu);
        const ref = try nk.sparseMqaAttn(cpu, q, kc, vc, inds, scale);
        defer _ = mlx.mlx_array_free(ref);
        try std.testing.expect((try maxAbsDiff(got_nax, ref, s)) < 2e-2);
    }
}

test "nemochonk prefill_kernels: moeRouterTopk sanitizes NaN and -Inf logits" {
    const s = mlx.gpuStream();
    if (!mlx.streamIsGpu(s) or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const rows: usize = 4;
    const e_cnt: usize = 512;
    const topk: usize = 10;
    var lbuf: [rows * e_cnt]f32 = undefined;
    const nan_v = std.math.nan(f32);
    const ninf_v = -std.math.inf(f32);
    const pinf_v = std.math.inf(f32);
    // Row 0: all NaN; Row 1: all -Inf; Row 2: mixed NaN, -Inf, +Inf, and 3 finite values; Row 3: all -Inf with finite bias
    for (0..e_cnt) |e| {
        lbuf[0 * e_cnt + e] = nan_v;
        lbuf[1 * e_cnt + e] = ninf_v;
        lbuf[2 * e_cnt + e] = if (e == 7) 2.5 else if (e == 130) -1.0 else if (e == 400) 0.5 else if (e % 3 == 0) nan_v else if (e % 3 == 1) ninf_v else pinf_v;
        lbuf[3 * e_cnt + e] = if (e % 2 == 0) ninf_v else nan_v;
    }
    var bbuf: [e_cnt]f32 = undefined;
    for (0..e_cnt) |e| bbuf[e] = if (e == 5) nan_v else 0.01 * @as(f32, @floatFromInt(e % 17));

    const logits = mlx.mlx_array_new_data(&lbuf, &.{ @intCast(rows), @intCast(e_cnt) }, 2, .float32);
    defer _ = mlx.mlx_array_free(logits);
    const biases = mlx.mlx_array_new_data(&bbuf, &.{@intCast(e_cnt)}, 1, .float32);
    defer _ = mlx.mlx_array_free(biases);

    for ([_]bool{ false, true }) |logit_sp| {
        const got = (try moeRouterTopk(s, logits, biases, @intCast(topk), 3.16, logit_sp)).?;
        defer _ = mlx.mlx_array_free(got.inds);
        defer _ = mlx.mlx_array_free(got.weights);
        try mlx.check(mlx.mlx_array_eval(got.inds));
        try mlx.check(mlx.mlx_array_eval(got.weights));
        const gi = mlx.mlx_array_data_uint32(got.inds).?;
        const gw = mlx.mlx_array_data_float32(got.weights).?;
        for (0..rows) |r| {
            var seen: [e_cnt]bool = @splat(false);
            for (0..topk) |k| {
                const eid = gi[r * topk + k];
                const wt = gw[r * topk + k];
                try std.testing.expect(eid < e_cnt);
                try std.testing.expect(!seen[eid]);
                seen[eid] = true;
                try std.testing.expect(std.math.isFinite(wt));
            }
        }
    }
}
