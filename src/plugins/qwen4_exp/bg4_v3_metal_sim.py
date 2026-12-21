"""Compile the sectioned shader as cooperative C++20 kernels against Zig forwardRef."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import subprocess
import tempfile

# D, I, top, GU rotation, down rotation, hot bits, high GU, high down, low GU, low down
rates = (15, 20, 25, 30, 35)
cases = [(1024, 256, 3, 1024, 256, 0, *(rates[i:] + rates[:i])[:4]) for i in range(5)]
cases += [(1024, 512, 3, 1024, 512, bits, 35, 30, 25, 20) for bits in (0, 8, 6)]
cases += [(2048, 512, 8, 1024, 256, bits, 15, 20, 30, 35) for bits in (0, 8, 6)]
cases += [(4096, 256, 3, 1024, 256, 6, 30, 15, 25, 35),
          (4352, 256, 3, 256, 256, 0, 25, 35, 20, 15),
          (1024, 512, 9, 1024, 512, 8, 30, 15, 35, 25),
          (4352, 512, 9, 256, 512, 6, 20, 25, 15, 30)]

TASK_FNS = ("dot1_sub8", "dot1_m_sub8", "scalar_tile", "matrix_tile", "tile", "fwht_fast")


def emit(folder):
    sections = dict(part.split("\n", 1) for part in
                    Path("kernels/qwen4_bg4_v3.metal").read_text().split("// @section ")[1:])
    for name, src in sections.items():
        if name == "end":
            continue
        if name == "common":
            src = src[src.index("namespace q4bg"):].replace("threadgroup ", "")
            src = src.replace("constant ", "constexpr ")
            for fn in TASK_FNS:
                src = re.sub(rf"inline void ({fn}\b)", r"inline Task \1", src)
            src = src.replace("static inline void run(", "static inline Task run(")
        elif name != "bg4_reduce":
            src = re.sub(r"^threadgroup ", "static ", src, flags=re.M)
            src = src.replace("return;", "co_return;") + "\nco_return;\n"
        # Yield on barriers and intra-simdgroup shuffles, propagating helper suspensions.
        src = re.sub(r"threadgroup_barrier\(.*?\);", "co_yield __LINE__;", src)
        src = re.sub(r"\bsimd_shuffle_up\(", "SIM_SHUF_UP(", src)
        src = re.sub(r"\bsimd_shuffle_down\(", "SIM_SHUF_DOWN(", src)
        src = re.sub(r"\bsimd_shuffle_xor\(", "SIM_SHUF_XOR(", src)
        src = re.sub(r"\bsimd_shuffle\(", "SIM_SHUF(", src)
        pat = "|".join(TASK_FNS)
        src = re.sub(rf"((?:q4bg::)?(?:{pat})<[^;]+);", r"CALL(\1);", src)
        src = re.sub(r"(TileRun<[^;]+::run\([^;]+);", r"CALL(\1);", src)
        (folder / (name + ".inc")).write_text(src)


def run(folder, index):
    geom = ",".join(map(str, cases[index]))
    exe = folder / str(index)
    subprocess.run([os.getenv("CXX", "g++"), "-std=c++20", "-O1", "-g0", "-no-pie",
                    "-fsanitize=address,undefined,bounds", "-fno-sanitize-recover=all",
                    "-fno-omit-frame-pointer", "-I", str(folder), f"-DGEOM={geom}",
                    *(["-DSTRESS"] if index == 0 else []),
                    "bg4_v3_metal_sim.cpp", str(folder / "libbg4_v3_sim.so"), "-Wl,-rpath,$ORIGIN", "-o", str(exe)], check=True)
    result = subprocess.check_output([str(exe)], text=True)
    print(geom, result.strip(), flush=True)
    return [float(v) for v in result.split()]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        root = Path(tmp).resolve()
        emit(root)
        subprocess.run([os.getenv("ZIG", "zig"), "build-lib", "-dynamic", "-O", "ReleaseSafe",
                        "-lc", "bg4_v3_sim.zig", f"-femit-bin={root}/libbg4_v3_sim.so"], check=True)
        with ThreadPoolExecutor(max_workers=int(os.getenv("JOBS", "3"))) as pool:
            results = list(pool.map(lambda i: run(root, i), range(len(cases))))
        for name, values in zip(("decode", "MTP4", "BM8", "BM32"), zip(*results)):
            print(name, sum(v >= 0 for v in values), "max_abs", max(values))
