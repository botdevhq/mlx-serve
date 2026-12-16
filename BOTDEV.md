# botdevhq/mlx-serve (`v26.12.4-botdev.2`)

`botdevhq` performance fork of [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) based on upstream `80260274`, adding Apple Silicon Metal 4 multi-stream DeepSeek-V4.1 speedups, DSpark group scheduling fixes, and native FITQ 1.0 serving.

Previous `v26.11.4` fork history is preserved on branch [`v26.11.4-botdev`](https://github.com/botdevhq/mlx-serve/tree/v26.11.4-botdev) and tag `v26.11.4-botdev.5`.

## Verified M5 Ultra 256 GB Results

Measured on [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB) on a 256 GB Mac Studio (M5 Ultra), zero swap, 100% needle retrieval:

| Workload | Stock `mlx-serve` | `v26.12.4-botdev.1` (wall / steady) | Speedup (wall) |
|---|---:|---:|---:|
| 1 stream (`c=1` code) | 103.9 tok/s | 129.3 / 130.4 tok/s | +24% |
| 4 streams (`c=4` code) | 140.1 tok/s | 191.4 / 226.7 tok/s | +36% |
| 8 streams (`c=8` code, greedy) | 181.3 tok/s | 238.4 / 288.0 tok/s | +31% |
| 8 streams (`c=8` code, `T=0.6`) | — | 225.7 / 273.9 tok/s | — |
| 4 streams shared KB (`c=4`) | 106.6 tok/s | 192.6 / 212.1 tok/s | +80% |
| 8 streams shared KB (`c=8`) | 129.7 tok/s | 201.0 / 395.6 tok/s | +55% |
| Long context (`4 x 32K`, 4/4 needles) | — | 146.0 tok/s steady (206.6 GiB wired) | — |
| Long context (`8 x 16K`, 8/8 needles) | — | 277.5 tok/s steady (207.3 GiB wired) | — |
| Single 245K needle prompt | — | 4,984 tok/s prefill, 94.8 tok/s decode (209.1 GiB wired, 0 MB swap) | — |

Compatible with all `botdevhq` DeepSeek-V4.1-Flash-1214 builds:
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless)

## Key Additions Over Upstream `80260274`

- **Batched multi-stream decode attention (`dec_attn_batched.metal` + `PER_ROW` merge):** Runs up to 8 concurrent sequence states in one Metal dispatch across all 40 layers (`-560` GPU dispatches/step and `-40` head concats at `c=8`), plus compact `6,144 B` probability scratch in `dec_attn.metal`.
- **Zero-transpose grouped MXFP8 `wo_a` NAX (`dec_wo_a_grp_nax.metal`):** Metal 4 NAX kernel reading `[L, 8, 4096]` directly across the `L=6..17` small-batch gap (`SPLIT_K=2`, 3 runtime PSOs).
- **Hoisted Engram & fused compression:** Wires `batchedSpanIn` (`-2.17 GB/step` Engram read overhead at `c=8`), `compressFused`, batched `ropeTail`/`kvRow`/`ropeQat`, and wide-row `moe_fp4` decode fusion up to 16 rows.
- **DSpark scheduling & batched sampling:** Smooth `c=1` verify cost model, `GroupCost` tuned to empirical M5 Ultra verify slope (`PER_ROW = 1.40`), and batched stochastic (`T > 0`) accept evaluation removing per-slot sync stalls.
- **Native FITQ 1.0 SDK & serving:** Full FITQ 1.0 reader, parallel NVMe loader, zero-barrier `t3`/`t5` kernels, `plain8` NAX, `M>=2` NAX, zero-sort small-batch MoE, fused dense row projections, and exact `F32 -> BF16` narrowing.
- **DeepSeek-V4.1-Flash-1214 256 GB v2 inference support:** Metal inference kernels (`swar_t128_mlx_serve.metal` + `swar_t128_dispatch.zig`) for [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2).

## Build From Source (Apple Silicon)

Requires macOS 26.2+ on Apple Silicon, Xcode 26.2+ with Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`), and Homebrew.

```bash
git clone --recurse-submodules https://github.com/botdevhq/mlx-serve
cd mlx-serve
brew bundle install --file=Brewfile
./scripts/fetch-zig.sh
./scripts/fetch-llama.sh
./scripts/build-mlx.sh
./.zig-toolchain/zig build -Doptimize=ReleaseFast
```
