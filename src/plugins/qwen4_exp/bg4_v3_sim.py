"""FP32 scalar control for decode and BM8. See bg4_v3_metal_sim.py for BM32."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

BM = 8
RATES = (15, 20, 25, 30, 35)
U = np.uint32
F = np.float32
rng = np.random.default_rng(3001)


def unpack(words, rate, k):
    # Packed 32-bit Metal arithmetic, independent of the scalar Zig decoder.
    bits = 6 if rate % 10 else 4
    sw = k // 128 * bits
    g = np.arange(k // 4, dtype=U)
    end = (g + 1) * bits
    wi = (end - 1) >> 5
    shift = (-end) & 31
    prev = words[:, wi - np.minimum(wi, 1)] * (wi != 0)
    word = (words[:, wi] >> shift) | ((prev << 1) << (31 - shift))
    edge = word & ((256 << bits) - 1)
    x = edge ^ (edge >> 7) ^ 0x2A55
    a = x * np.array([2256053735, 2307823053, 757290639, 202243275], U)[g & 3]
    b = x * np.array([3975542247, 4239313087, 1619884813, 2437584051], U)[g & 3] + 0x5B93A71D
    c = ((a >> 3) & 0x1F1F1F1F) + ((b >> 3) & 0x1F1F1F1F)
    c += ((a & 0x07070707) + (b & 0x07070707)) << 2
    fine = 0 if rate == 15 else 1 if rate < 30 else 2
    delta = (0, 32, 24, 18, 12)[RATES.index(rate)]
    if fine:
        n = 8 // fine
        c += delta * ((words[:, sw + g // n] >> (fine * (g % n))) & (((1 << fine) - 1) * 0x01010101))
    bias = 59 + ((1 << fine) - 1) * delta // 2
    packed = (c + (128 - bias) * 0x01010101) ^ 0x80808080
    return np.ascontiguousarray(packed).view(np.int8).reshape(len(words), k).astype(F)


def rotate(x, signs, rot):
    x = (x * signs).reshape(-1, rot)
    tid = np.arange(rot // 2)
    h = 1
    while h < rot:
        j = tid + (tid & -h)
        a, b = x[:, j], x[:, j + h]
        x[:, j], x[:, j + h] = a + b, a - b
        h *= 2
    return x.reshape(-1, signs.size) * F(1 / np.sqrt(rot))


def projection(n, k, rate):
    words = rng.integers(0, 2**32, (n, k // 128 * (rate // 5 * 2)), dtype=U)
    scales = rng.uniform(0.4, 1.2, n).astype(F) / np.sqrt(F(k))
    return words, scales.astype(np.float16)


def affine(count, n, k):
    # Exact g64 wire fixtures. Use both scale signs and include both endpoints
    # in every group. Pack by shifts, then unpack separately via unsigned bytes.
    shape = (count, n, k // 64)
    q = rng.integers(0, 256, (*shape, 64), dtype=np.uint8)
    q[..., :4] = [0, 127, 128, 255]
    scale = rng.uniform(0.4, 1.2, shape) / (128 * np.sqrt(k))
    scale *= rng.choice([-1, 1], shape)
    scale = scale.astype(np.float16)
    bias = (-rng.integers(128, 144, shape) * scale.astype(F)).astype(np.float16)
    w = q.reshape(count, n, k // 4, 4).astype(U)
    words = np.bitwise_or.reduce(w << np.arange(0, 32, 8, dtype=U), axis=-1)
    packed = words.astype("<u4", copy=False).view(np.uint8).reshape(q.shape)
    np.testing.assert_array_equal(packed, q)
    values = packed.astype(F) * scale[..., None].astype(F) + bias[..., None].astype(F)
    return (words, scale, bias), values.reshape(count, n, k)


def dot(x, w, scale):
    # The same 32 lanes, four adjacent elements per load, one lane
    # accumulator per token. Work in blocks to bound simulation memory.
    out = np.empty((len(x), len(w)), F)
    for start in range(0, len(w), 64):
        a = w[start:start+64]
        v = (x[:, None, :] * a).reshape(len(x), len(a), -1, 32, 4)
        v = (v[..., 0] + v[..., 1]) + (v[..., 2] + v[..., 3])
        lanes = np.add.accumulate(v, axis=2)[:, :, -1]
        for h in (16, 8, 4, 2, 1):
            lanes = lanes[..., :h] + lanes[..., h:]
        out[:, start:start+64] = lanes[..., 0]
    return out * scale


def cache(x):
    # Model a 256-thread float4 copy, including the direct-load fallback.
    if x.size > 4096:
        return x
    src = x.reshape(-1, 4)
    buf = np.full_like(src, np.nan)
    for start in range(0, len(src), 256):
        g = start + np.arange(min(256, len(src) - start))
        buf[g] = src[g]
    return buf.reshape(x.shape)


def tile_input(x, indices):
    src = x.reshape(len(x), -1, 4)
    out = np.zeros((BM, src.shape[1], 4), F)
    for start in range(0, src.shape[1], 64):
        buf = np.zeros((BM * 64, 4), F)
        for i in (np.arange(256), 256 + np.arange(256)):
            valid = i[i // 64 < len(indices)]
            buf[valid] = src[indices[valid // 64], start + (valid & 63)]
        out[:, start:start+64] = buf.reshape(BM, 64, 4)
    return out.reshape(BM, -1)


def routes(slots, experts):
    cap = (len(slots) + (BM - 1) * min(len(slots), experts)) // BM
    order = np.full(cap * BM, -1, np.int64)
    base = 0
    for first in range(0, experts, 256):
        counts = np.zeros(256, np.int64)
        pairs = np.flatnonzero((slots >= first) & (slots < first + 256))
        np.add.at(counts, slots[pairs] - first, 1)
        cursor = np.zeros(256, np.int64)
        for e in rng.permutation(np.flatnonzero(counts)):
            cursor[e] = base
            base += (counts[e] + BM - 1) // BM * BM
        for p in rng.permutation(pairs):
            e = slots[p] - first
            order[cursor[e]] = p
            cursor[e] += 1
    assert base <= len(order)
    np.testing.assert_array_equal(np.sort(order[order >= 0]), np.arange(len(slots)))
    for group in order.reshape(-1, BM):
        p = group[group >= 0]
        if p.size:
            assert np.all(group[:len(p)] == p) and np.all(slots[p] == slots[p[0]])
            yield p


def case(oracle, r, banks, sizes, d=256, mid=256, top=2, rg=256, rd=256, hot=0):
    rows, experts = max(sizes), top + 3
    hi = experts if banks == 1 else (experts + 1) // 2
    if hot:
        experts = max(8, top + 3)
        hi = experts - hot - (2 if banks == 2 else 0)
    rates = [RATES[(RATES.index(r) + j) % 5] for j in (0, 1, 2, 3)]
    meta = np.array([3001, 0, hot, hi, experts-hot-hi, *rates, rg, rd, 1], np.int32)
    remap = rng.permutation(experts).astype(np.int32)
    sg, sd = (rng.choice([-1, 1], n).astype(F) for n in (d, mid))
    x = rng.normal(0, 0.65, (rows, d)).astype(F)
    slots = np.tile(np.arange(top), (rows, 1))
    slots[:, -1] = experts - 1
    slots[0, 0] = 1 if top == 2 else top
    slots[2::5, 0] = top + 1
    slots[3::13, 0] = slots[3::13, -1]  # Repeated IDs still have distinct scores.
    slots[1::2] = slots[1::2, ::-1]
    if hot:
        # Hit both ends of each populated tier, including the last hot row.
        slots[:, 0] = np.arange(rows) % hot
        slots[:, -1] = hot + np.arange(rows) % (experts - hot)
        slots[0, :2] = [hot - 1, experts - 1]
        slots[3::13, -1] = slots[3::13, 0]
    ids = np.argsort(remap)[slots].astype(U)
    scores = rng.uniform(0.1, 1, (rows, top)).astype(F)
    scores /= scores.sum(axis=1, keepdims=True)
    args, decoded = [], {}
    for bank, count in enumerate([hi, experts-hot-hi]):
        for proj, (n, k) in enumerate([(2*mid, d), (d, mid)]):
            rate = rates[2*bank + proj]
            w, scale = projection(count*n, k, rate)
            args += [w, scale]
            unit = F({15: .054, 20: .042, 25: .048, 30: .042, 35: .048}[rate])
            for e in range(count):
                a = slice(e*n, (e+1)*n)
                decoded[(hot + e + bank * hi, proj)] = unpack(w[a], rate, k), scale[a].astype(F) * unit
    for proj, (n, k) in enumerate([(2*mid, d), (d, mid)]):
        if hot:
            tensors, values = affine(hot, n, k)
            args.extend(tensors)
            for e in range(hot):
                decoded[e, proj] = values[e], np.ones(n, F)
        else:
            w, scale = args[2*proj:2*proj+2]
            args.extend([w, scale, scale])
    ref = np.empty((rows, d), np.float64)
    buf = [remap, sg, sd, *args, x.astype(np.float64), ids, scores.astype(np.float64), ref]
    status = oracle(meta.ctypes.data, d, mid, top, rows, 8 if hot else 0, *(a.ctypes.data for a in buf))
    if status:
        raise RuntimeError(f"Zig oracle returned {status}")
    peak = 0
    for m in sizes:
        xr = rotate(x[:m], sg, rg)
        flat = remap[ids[:m]].ravel()
        groups = list(routes(flat, experts)) if m >= 16 else np.arange(m*top).reshape(-1, 1)
        raw = np.full((m*top, mid), np.nan, F)
        partial = np.full((m*top, d), np.nan, F)
        for p in groups:
            w, s = decoded[flat[p[0]], 0]
            if m < 16:
                # Two rows per SIMD group, gate and up interleaved.
                j = np.arange(mid).reshape(-1, 2)
                idx = np.stack([j, j + mid], axis=-1).ravel()
                z = dot(cache(xr[p//top]), w[idx], s[idx])
                gate, up = z[:, ::2], z[:, 1::2]
            else:
                gate, up = np.split(dot(tile_input(xr, p//top), w, s)[:len(p)], 2, axis=1)
            raw[p] = gate / (1 + np.exp(-gate)) * up
        act = rotate(raw, sd, rd)
        if m < 16:
            act = np.vstack([cache(block) for block in act.reshape(m, top, mid)])
        for p in groups:
            v = act[p] if m < 16 else tile_input(act, p)
            partial[p] = dot(v, *decoded[flat[p[0]], 1])[:len(p)]
        out = np.zeros((m, d), F)
        for k in range(top):
            out += scores[:m, k:k+1] * partial[k::top]
        err = np.max(np.abs(out - ref[:m]))
        assert err < 1e-5, (r, hot, banks, m, err)
        peak = max(peak, err)
    print(f"rate={r} hot={hot} banks={banks} D={d} I={mid} top={top} M={sizes} max={peak:.9g}", flush=True)
    return peak


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        lib = Path(tmp).resolve() / "oracle.so"
        subprocess.run([os.getenv("ZIG", "zig"), "build-lib", "-dynamic", "-O", "ReleaseSafe",
                        "-lc", "bg4_v3_sim.zig", f"-femit-bin={lib}"], check=True)
        oracle = ct.CDLL(str(lib)).oracle
        oracle.argtypes = [ct.c_void_p] + [ct.c_size_t] * 5 + [ct.c_void_p] * 21
        oracle.restype = ct.c_int
        sizes = [1, 4, 15, 16, 17, 32, 64, 129, 300]
        peaks = [case(oracle, r, banks, sizes, d=1024, rg=1024)
                 for r in RATES for banks in (1, 2)]
        peaks.append(case(oracle, 35, 2, [1, 4, 17], 2048, 512, 8, 1024, 256))
        peaks.append(case(oracle, 25, 1, [1, 16], 512, 512, 2, 512, 512))
        peaks.append(case(oracle, 15, 2, [1], 4352, 512, 9))
        hybrid = [case(oracle, r, banks, sizes, d=1024, rg=1024, hot=hot)
                  for r in RATES for banks, hot in ((1, 3), (2, 2))]
        hybrid.append(case(oracle, 35, 2, [1, 4, 17], 2048, 512, 8, 1024, 256, hot=2))
        hybrid.append(case(oracle, 25, 1, [1, 16], 512, 512, 2, 512, 512, hot=3))
        hybrid.append(case(oracle, 15, 2, [1], 4352, 512, 9, hot=2))
        for m, experts in [(16385, 256), (1024, 513)]:
            for start in range(0, m, 1024):
                list(routes(rng.integers(0, experts, 8*min(1024, m-start)), experts))
        count = len(sizes)*len(RATES)*2+6
        print(f"{count} pure max={max(peaks):.9g}, {count} hybrid max={max(hybrid):.9g}. Routing stress passed.")
