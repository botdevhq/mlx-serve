#!/usr/bin/env python3
"""GLM-5.3's MTP layer for the affine module's draft lane, from the release's own shards (numpy only).

  glm53_mtp_affine.py --src <zai-org/GLM-5.3 shard dir> --dst <dir> [--layer 78]
      writes <dir>/mtp/mtp-residents.safetensors (the engine's `mtp.residentSpec(.affine)`): the layer's residents in
      BF16 (FP8 e4m3 weights times their 128x128 `weight_scale_inv` blocks, rounded to nearest even; BF16 and F32
      tensors as stored), and its 256 routed experts as `mlp.switch_mlp.{gate,up,down}_proj.{weight,scales,biases}`
      quantized to 4-bit affine at group 64 by MLX's `affine_quantize` rule (f32 min / max per group, the edge's code,
      scales and biases rounded to BF16 after). Written to a temporary name, then renamed. The source is only read.
      Every read and write is past the page cache on macOS (F_NOCACHE): the box's file cache stays the service's.
  glm53_mtp_affine.py --selftest
      the FP8 table, the BF16 rounding and the quantizer on small arrays (no files).
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

GROUP = 64
BITS = 4
F_NOCACHE = 48   # macOS fcntl


def nocache(fd):
    if sys.platform == "darwin":
        import fcntl
        fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def fp8_e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            t[b] = np.nan
        elif e == 0:
            t[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            t[b] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return t


FP8 = fp8_e4m3_table()


def bf16_bits(x):
    """f32 -> bf16 bit patterns, round to nearest even (NaN kept NaN)."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(x)
    if nan.any():
        r[nan] = np.uint16(0x7FC0)
    return r


def bf16_to_f32(b):
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def affine_quantize(w):
    """MLX's affine_quantize fallback at 4 bits, group 64, on f32 `w` [out, in] (BF16 values): the packed codes
    uint32 [out, in / 8], scales and biases as BF16 bits [out, in / 64]."""
    out, inn = w.shape
    g = w.reshape(out, inn // GROUP, GROUP)
    wmax = g.max(axis=-1, keepdims=True).astype(np.float32)
    wmin = g.min(axis=-1, keepdims=True).astype(np.float32)
    n_bins = np.float32((1 << BITS) - 1)
    mask = np.abs(wmin) > np.abs(wmax)
    scales = np.maximum((wmax - wmin) / n_bins, np.float32(1e-7))
    scales = np.where(mask, scales, -scales)
    edge = np.where(mask, wmin, wmax)
    q0 = np.rint(edge / scales)
    with np.errstate(divide="ignore", invalid="ignore"):
        scales = np.where(q0 != 0, edge / q0, scales).astype(np.float32)
    biases = np.where(q0 == 0, np.float32(0), edge).astype(np.float32)
    q = np.clip(np.rint((g - biases) / scales), 0, n_bins).astype(np.uint32).reshape(out, inn // 8, 8)
    packed = np.zeros((out, inn // 8), np.uint32)
    for j in range(8):
        packed |= q[:, :, j] << np.uint32(4 * j)
    return packed, bf16_bits(scales.reshape(out, -1)), bf16_bits(biases.reshape(out, -1))


def dequant_affine(packed, sc, bi):
    out = packed.shape[0]
    q = np.stack([(packed >> np.uint32(4 * j)) & np.uint32(15) for j in range(8)], axis=-1).reshape(out, -1, GROUP).astype(np.float32)
    return (q * bf16_to_f32(sc)[:, :, None] + bf16_to_f32(bi)[:, :, None]).reshape(out, -1)


class Shards:
    def __init__(self, src):
        self.src = src
        idx = json.load(open(os.path.join(src, "model.safetensors.index.json")))
        self.where = idx["weight_map"]
        self.headers = {}
        self.fds = {}

    def _open(self, fname):
        if fname not in self.headers:
            fd = nocache(os.open(os.path.join(self.src, fname), os.O_RDONLY))
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, n, 8))
            self.headers[fname] = (8 + n, hdr)
            self.fds[fname] = fd
        return self.headers[fname]

    def has(self, name):
        return name in self.where

    def meta(self, name):
        base, hdr = self._open(self.where[name])
        return hdr[name]

    def raw(self, name):
        fname = self.where[name]
        base, hdr = self._open(fname)
        t = hdr[name]
        b, e = t["data_offsets"]
        buf = os.pread(self.fds[fname], e - b, base + b)
        assert len(buf) == e - b, (name, len(buf), e - b)
        return t, np.frombuffer(buf, np.uint8)

    def f32(self, name):
        """The tensor as f32: FP8 times its block scales, BF16 / F32 as stored."""
        t, buf = self.raw(name)
        shape = t["shape"]
        dt = t["dtype"]
        if dt == "F8_E4M3":
            w = FP8[np.asarray(buf)].reshape(shape)
            st, sb = self.raw(name + "_scale_inv")
            assert st["dtype"] == "F32", (name, st["dtype"])
            s = np.frombuffer(sb, np.float32).reshape(st["shape"])
            rows, cols = shape
            s_full = np.repeat(np.repeat(s, 128, axis=0)[:rows], 128, axis=1)[:, :cols]
            return (w * s_full).astype(np.float32)
        if dt == "BF16":
            return bf16_to_f32(np.frombuffer(buf, np.uint16)).reshape(shape)
        if dt == "F32":
            return np.frombuffer(buf, np.float32).reshape(shape).copy()
        raise SystemExit("%s: dtype %s not handled" % (name, dt))


def resident_names(L):
    p = "model.layers.%d." % L
    n = ["enorm.weight", "hnorm.weight", "shared_head.norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight",
         "eh_proj.weight", "self_attn.q_a_proj.weight", "self_attn.q_a_layernorm.weight", "self_attn.q_b_proj.weight",
         "self_attn.kv_a_proj_with_mqa.weight", "self_attn.kv_a_layernorm.weight", "self_attn.kv_b_proj.weight", "self_attn.o_proj.weight",
         "self_attn.indexer.wq_b.weight", "self_attn.indexer.wk.weight", "self_attn.indexer.k_norm.weight", "self_attn.indexer.k_norm.bias",
         "self_attn.indexer.weights_proj.weight", "mlp.gate.weight", "mlp.gate.e_score_correction_bias",
         "mlp.shared_experts.gate_proj.weight", "mlp.shared_experts.up_proj.weight", "mlp.shared_experts.down_proj.weight"]
    return [p + x for x in n]


def convert(a):
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    L = a.layer if a.layer is not None else cfg["num_hidden_layers"]
    E = cfg["n_routed_experts"]
    H = cfg["hidden_size"]
    I = cfg["moe_intermediate_size"]
    sh = Shards(a.src)
    pre = "model.layers.%d." % L
    have = sorted(k for k in sh.where if k.startswith(pre))
    print("layer %d: %d tensors in the index, %d experts, hidden %d, inter %d" % (L, len(have), E, H, I), flush=True)
    # The plan: every tensor's name, dtype, shape, in file order.
    plan = []
    for n in resident_names(L):
        m = sh.meta(n)
        dt = m["dtype"]
        out_dt = "F32" if dt == "F32" else "BF16"
        plan.append((n, out_dt, list(m["shape"]), "res"))
    for proj, (o, i) in (("gate_proj", (I, H)), ("up_proj", (I, H)), ("down_proj", (H, I))):
        b = pre + "mlp.switch_mlp." + proj
        plan.append((b + ".weight", "U32", [E, o, i // 8], ("w", proj)))
        plan.append((b + ".scales", "BF16", [E, o, i // GROUP], ("s", proj)))
        plan.append((b + ".biases", "BF16", [E, o, i // GROUP], ("b", proj)))
    used = set(resident_names(L)) | {pre + "mlp.experts.%d.%s.weight" % (e, p) for e in range(E) for p in ("gate_proj", "up_proj", "down_proj")}
    extra = [k for k in have if k not in used and not k.endswith("_scale_inv")]
    if extra:
        raise SystemExit("tensors of layer %d this converter does not place: %s" % (L, extra[:8]))
    size = {"U32": 4, "BF16": 2, "F32": 4}
    hdr = {"__metadata__": {"format": "pt", "source": "zai-org/GLM-5.3 layer %d, experts affine 4-bit g64" % L}}
    off = 0
    for n, dt, shape, _ in plan:
        nb = size[dt] * int(np.prod(shape))
        hdr[n] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + nb]}
        off += nb
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    base = 8 + len(hj)
    os.makedirs(os.path.join(a.dst, "mtp"), exist_ok=True)
    final = os.path.join(a.dst, "mtp", "mtp-residents.safetensors")
    tmp = final + ".part"
    t0 = time.time()
    err = []
    with open(tmp, "wb") as f:
        nocache(f.fileno())
        f.write(struct.pack("<Q", len(hj)) + hj)
        f.truncate(base + off)
        for n, dt, shape, kind in plan:
            if kind != "res":
                continue
            x = sh.f32(n)
            assert list(x.shape) == shape, (n, x.shape, shape)
            f.seek(base + hdr[n]["data_offsets"][0])
            f.write(x.astype(np.float32).tobytes() if dt == "F32" else bf16_bits(x).tobytes())
        for proj in ("gate_proj", "up_proj", "down_proj"):
            b = pre + "mlp.switch_mlp." + proj
            w0 = hdr[b + ".weight"]["data_offsets"][0]
            scs, bis = [], []
            for e in range(E):
                w = bf16_to_f32(bf16_bits(sh.f32(pre + "mlp.experts.%d.%s.weight" % (e, proj))))
                q, s, bb = affine_quantize(w)
                if e % 64 == 0:
                    d = dequant_affine(q, s, bb)
                    err.append(float(np.abs(d - w).max() / (np.abs(w).max() + 1e-12)))
                f.seek(base + w0 + e * q.nbytes)
                f.write(q.tobytes())
                scs.append(s)
                bis.append(bb)
            f.seek(base + hdr[b + ".scales"]["data_offsets"][0])
            f.write(np.stack(scs).tobytes())
            f.seek(base + hdr[b + ".biases"]["data_offsets"][0])
            f.write(np.stack(bis).tobytes())
            print("  %s: %d experts quantized (%.0f s)" % (proj, E, time.time() - t0), flush=True)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, final)
    # The release's config beside the layer: a pack whose conversion stripped the MTP layer (num_nextn_predict_layers 0)
    # takes the lane's fields from it (the engine's mtp.checkConfigAt).
    with open(os.path.join(a.src, "config.json"), "rb") as fi, open(os.path.join(a.dst, "mtp", "config.json"), "wb") as fo:
        fo.write(fi.read())
    print("GLM53-MTP-AFFINE OK: %s, %d tensors, %d B, max |dequant - w| / max |w| %.4f (sampled experts), %.0f s"
          % (final, len(plan), base + off, max(err), time.time() - t0), flush=True)


def selftest():
    # FP8: 1.0 = 0x38, -2.0 = 0xC0, the largest normal 448 = 0x7E, the smallest subnormal 2^-9 = 0x01.
    assert FP8[0x38] == 1.0 and FP8[0xC0] == -2.0 and FP8[0x7E] == 448.0 and FP8[0x01] == 2.0 ** -9 and np.isnan(FP8[0x7F])
    # BF16 rounding: 1 + 2^-8 ties to even (1.0), 1 + 3 * 2^-9 rounds up.
    v = np.array([1.0, 1.0 + 2 ** -8, 1.0 + 3 * 2 ** -9, -3.5], np.float32)
    assert list(bf16_bits(v)) == [0x3F80, 0x3F80, 0x3F81, 0xC060], [hex(x) for x in bf16_bits(v)]
    rng = np.random.default_rng(1)
    w = bf16_to_f32(bf16_bits(rng.normal(0, 0.02, (16, 512)).astype(np.float32)))
    q, s, b = affine_quantize(w)
    d = dequant_affine(q, s, b)
    rel = np.abs(d - w).max() / np.abs(w).max()
    assert q.shape == (16, 64) and s.shape == (16, 8) and rel < 0.1, rel
    # A group of zeros: scale eps, bias 0, every code 0.
    q, s, b = affine_quantize(np.zeros((1, 64), np.float32))
    assert (q == 0).all() and bf16_to_f32(b)[0, 0] == 0
    print("selftest OK (max rel error %.4f)" % rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--layer", type=int)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.src or not a.dst:
        ap.error("--src and --dst")
    convert(a)


if __name__ == "__main__":
    main()
