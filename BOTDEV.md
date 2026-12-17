# botdevhq/mlx-serve (`v26.12.4-botdev.5`)

`botdevhq` performance fork of [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) based on upstream `80260274`, adding Apple Silicon Metal 4 multi-stream DeepSeek-V4.1 speedups, bit-exact 512 GB Lossless prefill/batch kernels, sandbox-safe port checks, DSpark group scheduling fixes, native FITQ 1.0 serving, `v2` (`SWAR-T128`) support, and `v3` (`BG4v3`) 2-tier trellis quantization + RHT-256 INT8 prefill acceleration.

Setup guide, 660-run prompt study, and 1-line agent installer: **[`https://bot.dev/local`](https://bot.dev/local)** · **[DeepSeek Prompt Guide](https://bot.dev/local/deepseek-prompting)**. Previous `v26.11.4` fork history is preserved on branch [`v26.11.4-botdev`](https://github.com/botdevhq/mlx-serve/tree/v26.11.4-botdev) and tag `v26.11.4-botdev.5`.

## Verified 256 GB M5 Ultra Results (`v3` vs `v2`, Same Machine & Binary, Prefix-Uncached)

Measured back-to-back on the same 256 GB Mac Studio (Apple M5 Ultra, 80-core GPU) with the exact same `v26.12.4-botdev.4` binary (`--ctx-size 262144 --max-concurrent 8 --kv-quant off --prefill-chunk 8192 --dspark --no-drafter --max-resident-models 1 --no-prefix-cache-ram --prefix-cache-entries 0`, stock `8 GiB` buffer-pool default, `0` prefix cache hits, `0` admission holds):

| Workload (Prefix-Uncached, 256 GB M5 Ultra) | Bot.dev `v2` (`SWAR-T128`) | Bot.dev `v3` (`BG4v3`) | `v3` vs `v2` |
|---|---:|---:|---:|
| **129K NIAH Prefill** (`128,897` tok, 50% depth, PASS, TTFT) | `2,912.2 tok/s` (`44.26s`) | **`6,407.4 tok/s`** (`20.12s`) | **`2.20x` (`+120.0%`)** |
| **129K NIAH Decode** (@ 129K context) | `86.81 tok/s` | **`104.98 tok/s`** | **`+20.9%`** |
| **38K Prefill** (`38,120` tok, TTFT) / Decode | `2,873.8` (`13.26s`) / `94.51 tok/s` | **`6,148.4`** (`6.20s`) / **`99.72 tok/s`** | **`2.14x` pf / `+5.5%` dec** |
| **9.5K Prefill** (`9,572` tok) / Decode | `2,890.7` / `81.05 tok/s` | **`4,497.6`** / **`96.31 tok/s`** | **`+55.6%` pf / `+18.8%` dec** |
| **4K Code (chat + `<think>`, `5,276` + `384`)** | `82.64 tok/s` (`2,641` pf) | **`107.32 tok/s`** (`4,133` pf) | **`+29.9%` dec / `+56.5%` pf** |
| **4K Greedy Code (pure Python, `4,322` + `384`)** | `109.00 tok/s` (`2,861` pf) | **`120.84 tok/s`** (`4,220` pf) | **`+10.9%` dec / `+47.5%` pf** |
| **Solo Decode (`c=1`, 3-run median / peak)** | `84.51` (`94.64` pk) tok/s | **`100.76`** (`103.08` pk) tok/s | **`+19.2%`** |
| **4 Concurrent Streams (`c=4`, wall / per-stream, 1 batch)** | `113.58` (`35.41`/s) tok/s | **`119.77`** (`35.00`/s) tok/s | **`+5.4%` wall / `-1.2%`/str** |
| **8 Concurrent Streams (`c=8`, wall / per-stream, 1 batch)** | `140.30` (`22.77`/s) tok/s | **`139.16`** (`23.18`/s) tok/s | **`-0.8%` wall / `+1.8%`/str** |
| **Memory Telemetry** (`vm_stat` snapshots through probes) | `216.21 GiB` wired after NIAH, `+11` load / `+0` run PO, `+0` Swap | **`217.08 GiB` wired after NIAH, `+17` load / `+0` NIAH / `+2` run PO, `+68` Swap pages (`1.06 MiB` in NIAH, `+0` after)** | **`+0` NIAH PO** |
| **64-Doc Quality vs Original 512 GB** (`1,470` pos; `v2`/`v1` historical same-probe refs) | `0.0293 KL_LB`, `0/633` confident flips | **`0.0270 KL_LB`, `#1 TV_LB 0.0550`, `0/633` confident flips** | **`-7.8%` KL (`3.78x` vs `v1`)** |

Compatible with all `botdevhq` DeepSeek-V4.1-Flash-1214 builds:
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3) (`BG4v3`, 212.83 GiB GPU weights)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless)

## Key Additions Over Upstream `80260274`

- **Bit-exact 512 GB Lossless speedup & sandbox-safe startup (`v26.12.4-botdev.5`):**
  - Strictly lossless native Metal 4 BF16/FP32 dispatch (`lossless_mlx_serve.metal` + `lossless_dispatch.zig`) for [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless): zero INT8 quantization, fused grouped BF16 `wo_a` / dense NAX GEMM, 2-pass radix top-k, coalesced Engram dequant, fused vec4 wide-reduce + hyper-connection expand, and single-TG counting MoE sort.
  - Matched warm ABBA on 512 GB M5 Ultra (`0` swapouts, `0.0` max abs logprob diff across all 1,536 probe positions and wide prompts): **`+5.07%`** 129K prefill (`4,811 -> 5,055 tok/s`), **`+2.42%`** 9.5K prefill, **`+1.95%`** 4K/5K prefill, and **`+1.42%`** at 8 concurrent streams (`153.8 -> 156.0 tok/s`).
  - Verified bit-exact (`0.0` max abs logprob diff across 36,671 entries, `0` swapouts, zero speed regression) on 256 GB `v3` (`BG4v3`).
  - Replaced outbound TCP `connect()` in `portInUse()` with a local `bind()` on `--host`, eliminating false `network-outbound` alerts under strict macOS sandboxes.

- **Batched multi-stream decode attention (`dec_attn_batched.metal` + `PER_ROW` merge):** Runs up to 8 concurrent sequence states in one partial-attention dispatch per layer, followed by a `PER_ROW` merge inside the layer loop, plus compact tile-dependent probability scratch in `dec_attn.metal` (`6,144 B` at 6 tiles).
- **Zero-transpose grouped MXFP8 `wo_a` NAX (`dec_wo_a_grp_nax.metal`):** Metal 4 NAX kernel reading `[L, 8, 4096]` directly across the `L=4..17` small-batch window (`SPLIT_K=2`).
- **Hoisted Engram & fused compression:** Wires `batchedSpanIn`, `compressFused`, batched `ropeTail`/`kvRow`/`ropeQat`, and wide-row `moe_fp4` decode fusion up to 16 rows.
- **DSpark scheduling & batched sampling:** Smooth `c=1` verify cost model, `GroupCost` tuned to empirical M5 Ultra verify slope (`PER_ROW = 1.40`), and batched stochastic (`T > 0`) accept evaluation removing per-slot sync stalls.
- **Native FITQ 1.0 SDK & serving:** Full FITQ 1.0 reader, parallel NVMe loader, barrier-free `t3`/`t5` inner loops, `plain8` NAX, `M>=2` NAX, zero-sort small-batch MoE, fused dense row projections, and exact `F32 -> BF16` narrowing where representable.
- **DeepSeek-V4.1-Flash-1214 256 GB v2 inference support (`v26.12.4-botdev.3`):** Metal inference kernels (`swar_t128_mlx_serve.metal` + `swar_t128_dispatch.zig`) for [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2) with zero-copy one-expert views, `SOLO` R=1 specialization, hoisted `decode_words_hot`, fused `routedWithSharedHc`, `qmm_wide_core`, and `wide_reduce`.
- **DeepSeek-V4.1-Flash-1214 256 GB v3 (`BG4v3`) & M5 Ultra prefill/decode engine (`v26.12.4-botdev.4`):**
  - New `BG4v3` codebook and wire format (`bg4_v3_mlx_serve.metal` + `bg4_v3_dispatch.zig`): 256-state MSB-first trellis, `PCG64(20261216)` odd multipliers, 5/3-bit byte-split algebraic unpack, single contiguous `[coarse | lane-strided fine]` row buffers, L0 kept fully native (384 MXFP4 experts), and asymmetric 2-tier cold rate dispatch across L1-L39 (`25/35` high tier + `20/30` low tier alongside 88 native MXFP4 hot experts per L1-L39 layer, `212.83 GiB` rounded GPU payload, 468 B delta vs `v2`).
  - **2.20x faster 129K prefill (`6,407.4 tok/s` / `20.12s` TTFT vs `v2`'s `2,912.2 tok/s` / `44.26s` TTFT):** Includes RHT-256 per-row INT8 NAX (`execution_simdgroups<8>` `128x128` dynK GEMM) across dense spine projections (`wq_b`, `wo_b`, `shared_gu`, `engram.wkv`, grouped fused-transpose `wo_a`), pure INT32 `multiply_accumulate` Cold MoE (`qmm_wide_core`), NAX-accelerated `hc_mix` + fused `hc_expand_norm_ss`, and an automatic process-shared `7,920 MiB` `WideReserve` pool (`dsv41_bg4_wide_reserve`, armed on `>= 8192`-row cold chunks and GPU forwards above `4,096` rows; attempts immediate rollback on partial arm failure, checks allocator stats, retries incomplete cleanup, and releases on decode, cancellation/slot release, errors, and teardown) running on the stock `8 GiB` MLX buffer-pool default (`217.08 GiB` wired after NIAH, `+17` load / `+0` NIAH / `+2` run Pageouts, `+68` swapout pages / `1.06 MiB` during NIAH and `+0` thereafter).
  - **+19.2% faster solo decode (`100.76 tok/s` median, `120.84 tok/s` 4K greedy Python code):** Includes 128-bit `uint4` loads, MXFP8 shared and MXFP4 hot loops (one scale FMA per 32 weights after dot products), `PASS=1/4` + `HOT_PASS=1/4` + `SH_PASS=1/4/6` decode dispatch, synchronized fused `bg4_dspark_attn` online-softmax FlashAttention, and fused `ly.q_kv` on DSpark stages.
  - **Verified quality (`1,470` common valid positions vs Original 512 GB reference):** `KL_LB = 0.0270` (`3.78x` vs historical `v1` `0.1022`, `-7.8%` vs historical `v2` `0.0293`), `TV_LB = 0.0550` (vs `v2` `0.0582`), `Top-1 = 92.18%` (`99.46%` Top-5, EN & EU Prose/Math `94.04%`), `0/633` (`0.00%`) confident flips; plus `29/29` (`100%`) Top-1 and `0/14` confident flips on long-context `M >= 900` cases vs our BF16-spine `v3` baseline (`mean_kl = 0.0119`, `med_kl = 0.0049`; 15 of 29 cases are `L >= 1,024`, INT8-eligible by length, and 14 are `L = 900`).

## Credits & Attribution

- **[FITQ](https://github.com/Morrowmake/fitq) by [@Morrowmake](https://x.com/Morrowmake) (Copyright 2026 Morrowmake, Apache-2.0):** Used in two scoped places in this runtime: (1) native FITQ 1.0 format serving in `src/sdk/quant/fitq/`, and (2) the Q3 SWAR integer codebook math (`t4`-family four-phase `K0`/`K1` multipliers, four-byte nibble-sum expression, and split coarse plus scaled fine correction decode design) adapted inside our legacy `v2` 7-bit (128-state) `SWAR-Trellis128` Metal kernel (`src/plugins/deepseek_v41/kernels/swar_t128_mlx_serve.metal`). From `v3` (`BG4v3`) onward, the new codebook, `PCG64(20261216)` odd multipliers, 256-state MSB-first state machine, single-buffer lane-strided wire format, and 2-tier dispatch are Bot.dev's own design (building on earlier Bot.dev routing, FWHT, HC, and tile scaffolding), drawing conceptually on published QTIP/QuIP# trellis quantization and coarse-plus-refinement trellises (including FITQ Q3). See [`NOTICE`](NOTICE) and [`LICENSE-APACHE-2.0`](LICENSE-APACHE-2.0).
- **[QTIP](https://github.com/Cornell-RelaxML/qtip) / QuIP# (Cornell RelaxML):** Published Hadamard rotation + Block-LDLQ Hessian error feedback + shift-register trellis quantization foundation.

## Recommended DeepSeek-V4.1-Flash-1214 Thinking Setup (credit `@CK2084`)

Applies to all `DeepSeek-V4.1-Flash-1214` builds (`512 GB Lossless`, `256 GB v3`, `256 GB v2`, and `256 GB v1`). DeepSeek-V4.1-Flash-1214 tends to over-ruminate inside `<think>` blocks under unguided `high` or `medium` reasoning effort, frequently hitting `8K-12K` token caps on complex tasks. We keep DeepSeek's original `chat_template.jinja` untouched so clients remain in control.

- **Coding, debugging, architecture:** set `reasoning_effort: "high"` (or `--thinking high`) + the 35-word prompt below (on live `256 GB v2` 8-task suite: `8/8` pass in `256.2s` vs `405.4s`, `1.58x` faster, `-43.5%` reasoning tokens; on the `v2` 6-prompt blind study: `#1` at `8.52/10` across 3 blind judges).
- **Faster everyday turns & simpler edits:** set `reasoning_effort: "medium"` (or `--thinking medium`) + the 35-word prompt below (passed `8/8` on `v2` in `274.4s` and `8/8` on an earlier `v3` 8-task run in `255.6s`; in the `v2` 6-prompt blind study, `medium + concise` ranked `#2` at `8.18/10` with `-62%` reasoning tokens relative to unguided `high` baseline).

*Setup guide, 660-run DeepSeek-V4.1 prompt study, and `pi` plugin (`botdevhq/pi-deepseek-flash`): [`https://bot.dev/local/deepseek-prompting`](https://bot.dev/local/deepseek-prompting).*

Recommended system prompt (credit [@CK2084](https://x.com/CK2084/status/2132928172266270733)):

```text
Minimize thinking tokens. Reason only as much as necessary. Do not loop, re-evaluate correct ideas, or generate long theoretical discussions. Prefer action and verification over endless deliberation. Be concise in both thinking and final response.
```

```bash
# Pi CLI / T3 Code (high for coding, medium for faster everyday turns)
pi --model <provider>/<model> --thinking high --append-system-prompt "Minimize thinking tokens. Reason only as much as necessary. Do not loop, re-evaluate correct ideas, or generate long theoretical discussions. Prefer action and verification over endless deliberation. Be concise in both thinking and final response."
```

For OpenAI API clients, Cursor, Cline, or Open WebUI, pass `"reasoning_effort": "high"` (or `"medium"`) and add the 35-word prompt above to your system prompt or custom instructions.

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
