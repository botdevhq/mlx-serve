# botdevhq/mlx-serve (`v26.12.4-botdev.8`)

`botdevhq` fork of [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve), based on upstream `80260274`. It adds Mistral 5 Nano 95B (`nemochonk`): 32 Metal kernels (19 native + 13 `BG4v3` compressed), the Tekken v15 tokenizer, native reasoning and tool-call parsing, and 3-step MTP. It also keeps the earlier DeepSeek-V4.1 work: faster multi-stream decoding, bit-exact 512 GB Lossless kernels, FITQ 1.0, and the `v2` and `v3` (`BG4v3`) compressed formats.

Setup guide, 660-run prompt study, and 1-line agent installer: **[`https://bot.dev/local`](https://bot.dev/local)** · **[DeepSeek Prompt Guide](https://bot.dev/local/deepseek-prompting)**. Previous `v26.11.4` fork history is preserved on branch [`v26.11.4-botdev`](https://github.com/botdevhq/mlx-serve/tree/v26.11.4-botdev) and tag `v26.11.4-botdev.5`.

## Verified Mistral 5 Nano 95B Results (`v26.12.4-botdev.8`, `botdev.7` & `botdev.6`, Prompt Cache Off)

All three builds keep all `512/512` routed experts and the full native 3-step MTP head intact in RAM with zero SSD offloading, and skip the `3.11 GiB` Pixtral vision tower when serving text-only.

> **Tested hardware:**
> - **64 GB build (`38.9 GiB` loaded):** Measured live on a **stock 64 GB Apple M4 Pro Mac mini** (`botdev.6`, macOS `26.7.1`, `iogpu.wired_limit_mb = 0`, zero `sysctl` changes, `nax off`, `40.4 GiB` wired after load, `42.1 GiB` peak wired, `0` swapouts, `0` Metal errors) AND on a **256 GB Apple M5 Ultra** (full 64-doc quality check, 12-task check, 129K planted-fact check, `0` pageouts, `0` swapouts). **Not re-measured on the M4 Pro since `botdev.6`.** Its `botdev.7` and `botdev.8` speeds were measured on the M5 Ultra only (Sections C and D).
> - **48 GB build (`31.0 GiB` loaded):** Measured live on the **stock 64 GB Apple M4 Pro Mac mini** (`botdev.8`, `2.8 GiB` wired before load, `32.7 GiB` wired after MTP load, `34.9 GiB` peak wired, `0` swapouts in both plain and MTP modes, `0` Metal errors) AND on the **256 GB Apple M5 Ultra** (`34.3 GiB` wired after load, `36.1 GiB` peak, `0` swapouts). Not yet tested on physical 48 GB Mac hardware.
> - **Lossless build (`54.5 GiB` loaded):** Measured on one **256 GB Apple M5 Ultra** (`57.9 GiB` wired after load, `59.7 GiB` peak, `0` swapouts). Not yet tested on physical 96 GB or 128 GB Macs; M3, M4, and M5 Max chips have less memory bandwidth than M5 Ultra, so expect lower speeds. Not re-measured since `botdev.6`.

> **Where the `botdev.8` speeds come from:** The matched `botdev.7 -> botdev.8` numbers (the 48 GB column in Section A and all of Section D) were timed on the Nano kernel commit (`f5795b7`), before the last additions merged into the final `v26.12.4-botdev.8` (`bfe79c92`). In the final build the `BG4v3` expert kernels take the same path for Nano's widths (`K_w1=768`, `K_w2=4096`). The merge also changed code Nano runs: the router kernel (M2 fix) and top-k selection in its 8 DSA layers on every chip, and on M5-class GPUs the new NAX attention kernels wherever Nano's shapes meet their gates. None of that was in the timed runs. The `nemochonk` unit tests and kernel contracts passed on the final merged build on both the M5 native path and the M1 to M4 path. We have not re-timed these tables on the final binary.

### A. Physical Stock 64 GB Apple M4 Pro Mac Mini (`iogpu.wired_limit_mb = 0`, Zero `sysctl`, `nax off`)

| Check (Stock 64 GB M4 Pro, `--ctx-size 65536`, `0` cached tok) | 64 GB BG4v3 (`38.9 GiB`, `botdev.6`) | 48 GB BG4v3 (`31.0 GiB`, `botdev.8`) |
|---|---:|---:|
| Startup time (`--no-mtp` / `--mtp`) | `10.2s` / `8.0s` | `6.8s` / `6.2s` |
| Wired memory (`vm_stat`, after MTP load / peak) | `40.4` / `42.1 GiB` | `32.7` / `34.9 GiB` |
| Swapping (`vm_stat` swapouts, plain / MTP) | `0` / `0` | `0` / `0` |
| One request, MTP off (Python / code / prose / reasoning) | `23.5 / 21.5 / 23.4 / 23.5 tok/s` | `26.8 / 25.9 / 26.7 / 26.7 tok/s` |
| One request, MTP on (same four) | **`30.6 / 36.0 / 28.1 / 34.6 tok/s`** (`1.39x` med) | **`43.6 / 48.0 / 38.1 / 42.0 tok/s`** (`1.60x` med) |
| 4 requests at once (`c=4`, total / each) | **`46.7`** (`13.7` each) tok/s | **`64.0`** (`17.9` each) tok/s |
| Planted fact at `4,453` / `36,313` tokens | Pass (`90.3` / `89.8 tok/s`) | Pass (**`412.0` / `384.2 tok/s`**) |
| Streaming tool call (`reasoning_effort: "medium"`) | Pass (`0` Metal errors) | Pass (`0` Metal errors) |

The `48 GB` `botdev.8` column was run back to back with `botdev.7` on the same machine. Against that matched `botdev.7` run:

| 48 GB build on the 64 GB M4 Pro | `botdev.7` | `botdev.8` | Change |
|---|---:|---:|---:|
| One request, MTP off (Python / code / prose / reasoning) | `24.0 / 23.4 / 23.9 / 23.9` | `26.8 / 25.9 / 26.7 / 26.7 tok/s` | `+10.7%` to `+12.0%` |
| One request, MTP on (same four) | `38.0 / 39.9 / 35.5 / 37.8` | `43.6 / 48.0 / 38.1 / 42.0 tok/s` | `+7.5%` to `+20.2%` |
| 4 requests at once (total / each) | `54.3` / `15.4` | `64.0` / `17.9 tok/s` | `+17.8%` / `+16.5%` |
| Read `4,453` / `36,313` tokens | `392.0` / `365.6` | `412.0` / `384.2 tok/s` | `+5.1%` / `+5.1%` |
| Peak wired memory (plain / MTP run) | `32.8` / `34.4 GiB` | `32.8` / `34.9 GiB` | `+0.0` / `+0.5 GiB` |

The 4,453-token row is the second of two 4K reads. The first read of the session ran at `396.6 tok/s` on `botdev.8` (`391.7` on `botdev.7`). All three planted-fact reads and the streaming tool call passed on both versions, with `0` swapouts and `0` Metal errors. For history, `botdev.7` had already sped up prompt reading on this machine about 4x over `botdev.6` (`92.1 -> 391.6 tok/s` at 4,453 tokens, `91.3 -> 364.6 tok/s` at 36,313). With more than one request decoding, MTP mostly sits idle, so the 4-request rows reflect plain batched decoding.

### B. 256 GB Apple M5 Ultra (`v26.12.4-botdev.6` Full Quality, Long-Context, and Throughput Comparison)

| Check (256 GB M5 Ultra, `0` cached tok) | Lossless (`54.5 GiB`) | 64 GB BG4v3 (`38.9 GiB`) | 48 GB BG4v3 (`31.0 GiB`) |
|---|---:|---:|---:|
| Total / text loaded tensors | `57.6` / `54.5 GiB` | `42.0` / `38.9 GiB` | `34.1` / `31.0 GiB` |
| Quality vs Lossless (`1,449` pos, KL / TV lower bound) | Baseline | **`0.0484`** / `0.0772` | `0.1665` / `0.1513` |
| Top-1 / Top-5 match vs Lossless | Baseline | **`88.34%`** / **`99.45%`** | `79.16%` / `96.96%` |
| Confident flips (`p >= 0.90`, `n=518`) | Baseline | **`1 / 518` (`0.19%`)** | `18 / 518` (`3.47%`) |
| Startup time (`--no-mtp` / `--mtp`) | `6.1s` / `5.1s` | `5.3s` / `3.4s` | `3.2s` / `2.9s` |
| Wired memory (`vm_stat`, after MTP load / peak) | `57.9` / `59.7 GiB` (`0` swap) | `42.2` / `44.0 GiB` (`0` swap) | `34.3` / `36.1 GiB` (`0` swap) |
| One request, MTP off (Python / code / prose / reasoning) | `80.4 / 79.7 / 79.6 / 80.0` | `76.1 / 75.8 / 76.0 / 76.0` | `77.7 / 77.6 / 77.8 / 77.8` |
| One request, MTP on (same four) | **`122.7 / 138.4 / 111.8 / 125.4`** | **`101.7 / 102.9 / 97.7 / 102.2`** | **`107.5 / 114.3 / 105.4 / 109.4`** |
| 4 requests at once (`c=4`, total / each) | `220.8` / `58.2 tok/s` | `185.5` / `49.1 tok/s` | `191.3` / `50.7 tok/s` |
| 8 requests at once (`c=8`, total / each) | `288.2` / `38.6 tok/s` | `234.1` / `31.4 tok/s` | `241.4` / `32.4 tok/s` |
| Planted fact at 4K / 32K / 129K | Pass x3 (`2,842 t/s` @ 129K) | Pass x3 (`2,684 t/s` @ 129K) | Pass x3 (`2,756 t/s` @ 129K) |
| 12-task coding, reasoning, tool check (`high` / `low`) | `10/12` / `11/12` | **`10/12` / `11/12`** | `9/12` / **`11/12`** |
| Live prompt format & tools (`chat-check`) | `7/7` exact, tools pass | `7/7` exact, tools pass | `7/7` exact, tools pass |

With more than one request decoding, MTP mostly sits idle, so the 4- and 8-request rows reflect plain batched decoding. Calibration note: `64 GB BG4v3` selected its 384 high-tier experts (`3.0/3.0` bpw) from live routing counts over the 64-doc corpus (in-sample for logprobs, held-out for all tasks and NIAH); `48 GB BG4v3` (`2.0/2.0` uniform) uses zero calibration (fully out-of-sample).

### C. `botdev.6` vs `botdev.7` on 256 GB Apple M5 Ultra

Same machine and matched prompts (`0` cached tokens, 2 runs each; decode speeds measured after the first token). "M1 to M4 path" forces the M5 onto the non-NAX path older Macs use. These M5 before/after tables were measured on the speed changes before the final round of fixes merged; on the final `botdev.7` build, the M5 Ultra read a 4,455-token prompt at `4,538 tok/s` native and `3,056 tok/s` on the M1 to M4 path, in line with the table, with `0` swapouts.

| Test (256 GB M5 Ultra, `botdev.6` -> `botdev.7`) | 64 GB BG4v3 (`38.9 GiB`) | 48 GB BG4v3 (`31.0 GiB`) |
|---|---:|---:|
| Read 4K / 32K tokens, M1 to M4 path | `737 / 723` -> **`2,947 / 2,830 tok/s`** | `746 / 736` -> **`2,851 / 2,900 tok/s`** |
| Read 4K / 32K tokens, M5 native | `4,171 / 3,783` -> **`4,487 / 4,095 tok/s`** | `4,522 / 4,122` -> **`4,635 / 4,245 tok/s`** |
| One request, MTP off, M5 native | `76.8` -> **`80.3 tok/s`** | `78.3` -> **`81.2 tok/s`** |
| One request, MTP on, M5 native (Python / code / prose) | `96.8 / 108.0 / 108.8` -> **`122.5 / 126.6 / 132.4`** | `112.6 / 118.1 / 105.1` -> **`127.6 / 128.1 / 119.8`** |
| One request, MTP on, M1 to M4 path (Python / code / prose) | `102.1 / 108.1 / 106.1` -> **`124.2 / 124.5 / 126.8`** | `110.0 / 110.3 / 109.2` -> **`123.3 / 135.4 / 126.0`** |
| 4 requests at once, total, M5 native / M1 to M4 path | `181 / 174` -> **`206 / 204 tok/s`** | `188 / 178` -> **`207 / 207 tok/s`** |
| 8 requests at once, total, M5 native | `228` -> **`259 tok/s`** | `235` -> **`265 tok/s`** |

MTP speed depends on draft token acceptance, which varies from run to run (+/-10% on single requests). All 8 planted-fact checks passed; peak memory at 32K tokens is unchanged with `0` swapouts, `0` pageouts, and `0` Metal errors. On the 64 GB pack, the M1 to M4 path matches `botdev.6` greedy output character-for-character (`629/629` and `334/334` chars, `32/32` probe top-1).

### D. `botdev.7` vs `botdev.8` on 256 GB Apple M5 Ultra

Same machine and matched prompts, back to back (`0` cached tokens, medians of 3 runs on `botdev.7` and 2 on `botdev.8`; decode speeds measured after the first token). "M1 to M4 path" forces the M5 onto the non-NAX path older Macs use. Prompt reads are the second of two 4K reads and one 32K read. The 4- and 8-request rows use the Python chat prompt. See "Where the `botdev.8` speeds come from" above: these were timed on the Nano kernel commit, not the final binary.

| Test (256 GB M5 Ultra, `botdev.7` -> `botdev.8`) | 64 GB BG4v3 (`38.9 GiB`) | 48 GB BG4v3 (`31.0 GiB`) |
|---|---:|---:|
| Read 4K / 32K tokens, M1 to M4 path | `3,050 / 2,852` -> **`3,270 / 3,041 tok/s`** | `3,042 / 2,849` -> **`3,348 / 3,062 tok/s`** |
| Read 4K / 32K tokens, M5 native | `4,601 / 4,104` -> **`4,641 / 4,422 tok/s`** | `4,421 / 4,142` -> **`4,826 / 4,562 tok/s`** |
| One request, MTP off, M5 native / M1 to M4 path | `80.3 / 80.3` -> **`87.7 / 87.7 tok/s`** | `81.6 / 81.4` -> **`89.2 / 89.1 tok/s`** |
| One request, MTP on, M5 native (Python / code / prose) | `126.2 / 126.0 / 127.9` -> **`128.2 / 135.1 / 127.5`** | `126.3 / 128.1 / 121.4` -> **`135.1 / 147.7 / 134.7`** |
| One request, MTP on, M1 to M4 path (Python / code / prose) | `123.2 / 124.4 / 132.0` -> **`132.7 / 137.7 / 132.5`** | `128.1 / 140.1 / 124.2` -> **`135.8 / 136.7 / 137.1`** |
| 4 requests at once, total, M5 native / M1 to M4 path | `205.5 / 204.4` -> **`224.9 / 231.5 tok/s`** | `208.2 / 206.6` -> **`233.2 / 238.2 tok/s`** |
| 8 requests at once, total, M5 native | `259.5` -> **`327.6 tok/s`** | `264.4` -> **`335.4 tok/s`** |

MTP-off decode rose about 9% on both packs and both paths, and 8 requests at once rose 26% to 27%. MTP speed depends on draft token acceptance (+/-10% on single requests), so two MTP cells are flat or slightly down inside that noise (`127.9 -> 127.5` and `140.1 -> 136.7`). All 12 planted-fact reads passed. Wired memory at the end of each run is within `0.1 GiB` of `botdev.7` (`44.0 GiB` on the 64 GB pack, `36.1 GiB` on the 48 GB pack), with `0` swapouts, `0` pageouts, and `0` Metal errors.

Output check against `botdev.7` on the same weights (32 probe positions plus two greedy completions): `botdev.8` changes the order of some floating-point sums, so logits move slightly. The 64 GB pack matched top-1 at `31/32` on the M5 native path and `32/32` on the M1 to M4 path, with greedy output identical character-for-character on both (`629/629` and `334/334` chars). The 48 GB pack matched `30/32` on the M5 native path (both misses are near-ties below `0.35` probability) and its greedy output diverges partway (`339/698` and `22/369` chars). There were `0` confident flips in all three checks. The 48 GB pack was not checked on the M1 to M4 path. The quality numbers against Lossless in Section B were measured on `botdev.6` and were not re-run.

Compatible `botdevhq` Mistral 5 Nano 95B packs (licensed under Mistral 5 Ecosystem Open-Weight License, see `LICENSE.md`, attribution notice `2026 - Mistral`; Section 2 requires a separate Mistral license for MaaS operators or groups over $1B revenue, Section 3 exempts short internal testing):
- [`botdevhq/Mistral-5-Nano-95B-MLX-Lossless`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless): same weights as Mistral's runtime, `57.6 GiB` on disk, `54.5 GiB` text loaded. Built for 96-128 GB Macs, tested on 256 GB M5 Ultra.
- [`botdevhq/Mistral-5-Nano-95B-MLX-64GB`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-64GB): `BG4v3` mixed 2-tier (`384@3.0 + 128@2.0`), `42.0 GiB` on disk, `38.9 GiB` text loaded, `0.0484` KL. Verified live on stock 64 GB M4 Pro Mac mini (`botdev.6`) and 256 GB M5 Ultra.
- [`botdevhq/Mistral-5-Nano-95B-MLX-48GB`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-48GB): `BG4v3` uniform `2.0/2.0` bpw, `34.1 GiB` on disk, `31.0 GiB` text loaded, `0.1665` KL. Verified live on 64 GB M4 Pro Mac mini and 256 GB M5 Ultra; not yet tested on physical 48 GB hardware.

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

- **Mistral 5 (`nemochonk`) speed & fixes (`v26.12.4-botdev.8`):**
  - **32 Metal kernels (19 native + 13 `BG4v3` compressed, plus 3 shared header files, under `src/plugins/nemochonk/kernels/`):** Adds `dsa_topk_select` (exact O(N) radix top-k on M1 to M5, replacing a full `argpartition`) and two NAX kernels for M5-class GPUs, `dsa_indexer_score_nax` and `sparse_mqa_attn_nax`, with their shared `nax_header`. The universal DSA indexer and sparse MQA kernels remain the M1 to M4 path.
  - **Faster `BG4v3` prefill on every chip:** `bg4_v3_simd_qmm` threadgroup memory cut from `18.4` to `9.0 KiB` so 3 threadgroups fit per GPU core, `WPL8` word-per-lane decode in `bg4_qmv_batch` (32 rows per threadgroup instead of 4), vectorized RHT (`bg4_rht_half`, `bg4_rht_quant`) that skips `tanh` on non-positive activations, `tile_m=32` for M1 to M4 prefill chunks up to 1,024 rows, hardware-matrix `gdp_wy_prep`, sequence-tiled `gdp_conv_silu`, and `lm_head` evaluated on the last prompt row only.
  - **Faster decode:** coalesced word-per-lane `BG4v3` grouped decode with parallel `clamped_relu2`, retuned `lm_head_f32` tiles, runtime shape arguments in the decode kernels (no per-batch-size Metal JIT stalls), and single-launch batched GDP for concurrent requests.
  - **M2 `Bg4BadExpert` fix:** non-finite router scores could make `moe_router_topk` return an out-of-range expert ID, which raised `Bg4BadExpert` (reported on a 64 GB M2 Ultra). The kernel now sanitizes NaN and infinite scores, never re-selects a taken slot on ties, and always returns distinct in-range experts with finite weights. Covered by a new GPU unit test with NaN and infinite inputs, plus clearer error logging. Not yet re-run on M2 hardware by us.
  - **`ple_gpu` ceiling fix:** `--gpu-ceiling-gib` and `--memory-preset` now lower both memory limits in `src/plugins/qwen4_exp/ple_gpu.zig`, with a unit test.
- **Mistral 5 (`nemochonk`) speed & runtime updates (`v26.12.4-botdev.7`):**
  - **29 Metal kernels at that release (16 native + 13 `BG4v3` compressed):** Adds universal M1 to M4 tiled `BG4v3` prefill (`bg4_rht_half`, `bg4_v3_simd_qmm`, `bg4_prefill_reduce`), fused 1-kernel MoE router top-k (`moe_router_topk`), and zero-sync GPU-grouped decode with fused `w1` + `clamped_relu2` + `RHT-256` (`bg4_decode_prep`, `bg4_w1_grouped_rht256`, `bg4_w2_grouped`, `bg4_decode_reduce`).
  - **Long-context & Flash readiness:** Adaptive DSA `q_chunk` memory cap at `>= 65K` KV, 16-simdgroup sparse MQA for `h >= 24`, runtime shape arguments removing per-prompt-length Metal JIT stalls in GDP WY and DSA indexer kernels, and load-time validation rejecting unsupported `BG4v3` rotation sizes.
- **Mistral 5 (`nemochonk`) Apple Silicon inference engine (`v26.12.4-botdev.6`):**
  - **Full hybrid architecture plugin (`src/plugins/nemochonk/`):** Supports Mistral 5 Nano 95B (`dim=3072`, 40 blocks / 72 sublayers, 32 GDP + 8 DSA, 28 latent shortcut MoE + 4 dense FFN, 512 routed experts top-10 + 1 shared expert, 1M window tested to 129K) and shares core schema support with Flash 422B.
  - **Base Metal kernels:** `wide_residual_step`, `clamped_relu2`, `gdp_conv_silu`, `gdp_recurrence`, `gdp_mamba2_norm`, `gdp_wy_prep`, `gdp_wy_scan`, `fp8_e4m3_round`, `dsa_indexer_score`, `sparse_mqa_attn`, `sparse_mqa_split`, `dense_linear_decode`, `moe_mxfp4_w1`, `moe_mxfp4_w2`, `lm_head_f32`, plus 6 base `bg4_*` kernels. All 32 kernels in `botdev.8` have CPU/MLX or universal-kernel fallbacks and pass kernel contract Gates 1-5 across M1..M5 limits (the 3 NAX kernels are gated to M5-class GPUs).
  - **Native 3-step MTP speculative decoding:** Uses `mtp_layers.0` with exact verify/rollback over both GDP conv/SSM state and DSA sparse caches. Across 12 single-request runs, MTP accepted 1.14 draft tokens per round on average (37.9%) and never switched itself off.
  - **Tekken v15 tokenizer SDK & native Mistral 5 chat/reasoning/tool parser:** Unicode 15.1 pretokenizer (matches Mistral's reference encoder on 83/83 text vectors, 1000/1000 special IDs, all 8 official chat examples offline, and 7 of 7 live), typed renderer keeping untrusted user text as ordinary bytes, per-request `reasoning_effort` (`low`, `high`, `max`, plus automatic mapping for `minimal`/`medium`/`xhigh`/`none`), streaming `[THINK]` / `[/THINK]` splitting, and native `[TOOL_CALLS]` / `[ARGS]` function calling.
  - **Text-only vision weight skip gate:** Skips loading the `3.11 GiB` Pixtral vision tower when serving text-only, saving `3.11 GiB` of memory while keeping full checkpoint files intact.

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

- **[`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve) by [@ddalcu](https://x.com/ddalcu) (David Dalcu):** Upstream Apple Silicon MLX inference server, plugin SDK, speculative scheduler, and kernel contract framework that this fork builds on.
- **Mistral AI ([@MistralAI](https://x.com/MistralAI)) & Nemotron Coalition (Mistral AI + NVIDIA):** Pretraining and open-weight release of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, the Mistral 5 reference architecture, Tekken v15 tokenizer, and Mistral 5 Ecosystem Open-Weight License (`LICENSE.md`, attribution notice `2026 - Mistral`).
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
