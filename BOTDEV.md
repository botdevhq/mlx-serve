# botdevhq/mlx-serve (`v26.12.4-botdev.12`)

`botdevhq` fork of [`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve), based on upstream `80260274`. It adds Mistral 5 (`nemochonk`): 32 Metal kernels (19 native + 13 `BG4v3` compressed), the Tekken v15 tokenizer, native reasoning and tool-call parsing, 3-step MTP, lazy-loaded Pixtral vision, native Anthropic Messages API (`/v1/messages`) support for Claude Code, and universal Apple Silicon (M1 through M5) Metal kernels for compressed Qwen4 MoE builds. It also keeps the earlier DeepSeek-V4.1 work: faster multi-stream decoding, bit-exact 512 GB Lossless kernels, and the `v2` and `v3` (`BG4v3`) compressed formats.

Setup guide, client setup for `pi`, Claude Code, Cursor, Cline, and Open WebUI ([`bot.dev/local#connect`](https://bot.dev/local#connect)), 660-run prompt study, and 1-line installer: **[`https://bot.dev/local`](https://bot.dev/local)** · **[DeepSeek Prompt Guide](https://bot.dev/local/deepseek-prompting)**. Previous `v26.11.4` fork history is preserved on branch [`v26.11.4-botdev`](https://github.com/botdevhq/mlx-serve/tree/v26.11.4-botdev) and tag `v26.11.4-botdev.5`.

## What is new in `v26.12.4-botdev.12`

Prebuilt bundle: `mlx-serve-v26.12.4-botdev.12-darwin-arm64.tar.gz`, `108,658,186` bytes, SHA-256 `5b63469d5617e5f62dedd62d2354a375528e90b44cd6b48209afa2edcd54b561`. It is published at [`botdevhq/mlx-serve-releases`](https://huggingface.co/botdevhq/mlx-serve-releases) and installed by `botdev-local` `v0.2.5`.

- **M1 and M2 Mistral 5 long-prompt fix (Issues #4, #5, and #6):** Replaced all 10 `simdgroup_barrier(mem_flags::mem_threadgroup)` calls in `gdp_wy_prep.metal` and `gdp_wy_scan.metal` with uniform `threadgroup_barrier(mem_flags::mem_threadgroup)` so per-simdgroup scratch is ordered cleanly on Apple7 (M1) and Apple8 (M2) GPUs. Added a 64-chunk (`seq = 512`) repeatability and parity test, verified offline against Apple M1 (`g13`) and M2 (`g14`) Metal toolchain targets (Metal 3.1 and 4.1), and smoke-tested live on M4 Pro and M5 Ultra on multi-chunk long prompts.
- **Universal M1 to M5 Qwen4 compressed MoE Metal kernels:** Added coalesced 8-lane decode, tuned grouped-routing threshold (`rows >= 6`), bank-conflict-free prefill tiles, register-shuffle Hadamard transforms, and shared per-stage kernel caching for compressed Qwen4 builds. On Apple M4 Pro, this lifts 4K decode from 57 to 58 tok/s up to 65 to 70 tok/s (+14% to +21%, up to 102 tok/s with MTP) and 13K cold prefill from 528 to 539 tok/s up to 601 to 611 tok/s (+13% to +14%).

## What was new in `v26.12.4-botdev.11`

Prebuilt bundle: `mlx-serve-v26.12.4-botdev.11-darwin-arm64.tar.gz`, SHA-256 `a1b8142fa8096701ae3358bf8227991d3a622a8fa0430f6d8926e7c7d9d43c34`. Added direct FP32 quantized output head, auto-fast trellis kernels, per-expert lossless compaction support for Mistral 5 Flash 422B, `/v1/messages` `count_tokens` and disabled-thinking polish, and Cascade-3 thinking support.

## What was new in `v26.12.4-botdev.10`

Prebuilt bundle: `mlx-serve-v26.12.4-botdev.10-darwin-arm64.tar.gz`, `107,717,573` bytes, SHA-256 `3333dcf89a29cef4eea476df5ede49a92789cff3f88431322fb5d9c28426f015`. It is published at [`botdevhq/mlx-serve-releases`](https://huggingface.co/botdevhq/mlx-serve-releases) and installed by `botdev-local` `v0.2.1`.

### Native Anthropic `/v1/messages` for Mistral 5 (Claude Code)

Mistral 5 builds (48 GB, 64 GB, 96 to 128 GB, and 256 GB+) now serve `POST /v1/messages` natively through the Tekken v15 renderer and reply decoder, so Claude Code and other Anthropic Messages API clients work out of the box alongside `/v1/chat/completions`.

- **Full Messages feature set:** preserves system blocks (string or block array with `cache_control`), assistant thinking blocks, tool schemas and tool-call replay history, forced tool names, parallel tool limits, `stop_sequences`, `output_config.effort`, and ordered Pixtral image parts in user turns and tool results, over both JSON and SSE streaming.
- **Background-call friendly default:** on `/v1/messages` only, requests that omit both `thinking` and `output_config.effort` (such as Claude Code title/classifier calls with small `max_tokens`) default to `low` reasoning effort so they return visible text and `end_turn` reliably. Enabled `thinking` defaults to `high`; finite thinking budgets arm a native closer.
- **Zero leaked control tokens:** Tekken control tokens are filtered at the token-ID boundary and server-generated `toolu_*` IDs are emitted cleanly. `/v1/responses` still returns HTTP `400` with supported alternatives.
- **Live verification:** passed `tests/test_mistral5_anthropic.py --vision` (JSON + SSE, thinking, tool replay, omitted-thinking `max_tokens=256` check, and Pixtral vision) on both Apple M4 Pro (Nano 95B 48 GB and 64 GB) and Apple M5 Ultra (Nano 95B 48 GB and Flash 422B), with `0` leaked tokens, `0` HTTP `503`s, `0` swapouts, and `0` Metal errors.
- **Byte-identical default behavior:** with default settings, `botdev.10` produces byte-identical logprobs across all `1,536` lockbox probe rows on Nano 95B (48 GB and 64 GB) and `7/7` identical serial greedy outputs compared to `botdev.9`, with unchanged throughput.

### Kernel switches

Both switches default to off in `botdev.10`. In `botdev.11`, BG4 KSC6 defaults to auto.

- `MLX_SERVE_BG4_KSC6_FAST` controls six-bit-phase `BG4v3` kernels (rates `15`, `25`, `35`). Auto selects fast for ragged layers (Flash 422B R35). Dense layers use fast when `L <= 1024` and `U <= 4096` (Nano 95B). Wider dense layers (Flash 422B v2) use legacy. The load log reports the mode, source, widths and ragged flag. Set `1`, `yes`, `true` or `on` to force fast, or `0`, `no`, `false` or `off` to force legacy. Values ignore case. The paths sum floating-point terms in different orders.
- `MLX_SERVE_NEMOCHONK_MXFP8_QMV=1`: tries SDK QMV for 3- and 4-row NAX MXFP8 trunk shapes. Can also engage during 3- or 4-token hybrid prefix-cache prefill chunks (not only 3- or 4-stream decode), so single-stream outputs can differ when enabled. Kept off by default.

## What was new in `v26.12.4-botdev.9` (code commit `1a433c2e`)

Prebuilt bundle: `mlx-serve-v26.12.4-botdev.9-darwin-arm64.tar.gz`, `107,678,898` bytes, SHA-256 `0e0cf2d94d68492021dee98581a59bafe59f415bb1f812315d2d07f754fe5311`. It is published at [`botdevhq/mlx-serve-releases`](https://huggingface.co/botdevhq/mlx-serve-releases) and installed by `botdev-local` `v0.1.3`.

### Lazy Pixtral vision, on by default

Mistral 5 models now read images on `/v1/chat/completions` (OpenAI `image_url` parts). Nothing about the weights changed: all `276` Pixtral vision tensors were already in the three Nano 95B repos, so there is no model re-download for vision.

- **`0 GiB` until you send an image.** The server boots with no vision weights in memory (`vision=lazy bf16 resident=0` in the startup log). The first image loads the `3.11 GiB` BF16 tower.
- **Opt out with `--no-vision`.** `mlx-serve serve --no-vision` and `botdev-local run --no-vision` serve text only. Image requests then get a JSON HTTP `400` in `1` to `3 ms`, and `/v1/models` stops listing image input.
- **Tight mode on 48 GB Macs.** When the GPU memory ceiling leaves less than `6 GiB` above the loaded text weights, the server scales large screenshots down to at most `5,336` patches before encoding (a `1920x1080` frame becomes `1372x756`), then unloads the whole tower before the model reads the prompt.
- **Warm mode on 64 GB and larger Macs.** The tower stays loaded across follow-up images. It unloads after `60 s` without an image, or sooner if macOS reports memory pressure.
- **Repeat images are cheap.** A follow-up question about the same image reuses the cached image embedding and the prompt cache. A new chat that resends the image skips the vision encoder.
- **Still `/v1/chat/completions` only for Mistral 5.** `/v1/messages` and `/v1/responses` return HTTP `400` for these models.

DeepSeek-V4.1-Flash-1214 builds also take images. Their vision tower (`259` tensors) ships in both repos and loads with the model. Lazy loading, tight mode, and the checks below are Mistral 5 only, and we have not published a DeepSeek vision eval.

#### A. Vision checks on the final `botdev.9` binary

One suite, 49 pass/fail checks. Six screenshot tasks run over 7 generated test images: a code screenshot in a small font, a terminal traceback, a metrics table, a transparent PNG, a `1920x1080` frame with text in the corners, and a before/after pair. Then a three-request follow-up conversation on a fresh image, and a tool call made from an image. These are generated screenshot-style images, not photos or captures of real apps. Images are sent as base64 PNG `image_url` parts at temperature `0`.

| Check | 48 GB v2 build, M4 Pro held to a 36 GiB ceiling | 64 GB v2 build, stock 64 GB M4 Pro | 64 GB build (v1 weights), 256 GB M5 Ultra |
|---|---:|---:|---:|
| Server flags | `--gpu-ceiling-gib 36 --ctx-size 32768 --max-concurrent 2 --mtp` | `--ctx-size 65536 --max-concurrent 4 --mtp`, default GPU limit | M5 native path (`nax on`) |
| Vision weights loaded at boot | `0 GiB` (`31.00 GiB` text weights) | `0 GiB` (`38.88 GiB` text weights) | `0 GiB` (`38.88 GiB` text weights) |
| Mode | Tight | Warm | Warm |
| Checks passed | **`48 / 49`** | **`47 / 49`** | **`48 / 49`** |
| What missed | Read `0` for `O` in the transparent PNG | The same `0` for `O`, and a bug line number off by one (`18` for `19`) | The same `0` for `O` |
| HTTP `503` / Metal errors | `0` / `0` | `0` / `0` | `0` / `0` |
| Swapouts during the run | `0` | `31,268` pages (about `489 MiB`) of background apps, see note | `0` (`0` pageouts) |
| `1920x1080` frame | Scaled to `1372x756` (`5,292` patches, `1,350` image tokens), answered in `11.1 s`, all corner strings read | Full `1540x868` (`6,820` patches, `1,736` image tokens), all corner strings read | All corner strings read |
| Time to first token, same image (first ask / follow-up / new chat) | `6.31 s` / `0.48 s` / `3.06 s` | `6.14 s` / `3.05 s` / `2.99 s` | `0.48 s` / `0.09 s` / `0.28 s` |
| Tool call from a screenshot | Pass | Pass | Pass |
| Peak MLX memory | `35.26 GiB` under the `36 GiB` ceiling | `43.20 GiB` | `44.06 GiB` |
| Vision weights after an image | `0 GiB`: unloaded `3,184 MiB` before every prompt read (`8/8` cold encodes) | `3.11 GiB` warm, back to `0 GiB` after the idle timeout | `3.11 GiB` warm |
| Text reply before / after the run | Same output, speed within `1%` | Same output, speed within `1%` | Same output, speed within `1%` |
| Whole suite | `104.5 s` | `102.0 s` | `21.1 s` |

Notes on this table:

- The tight-mode column ran on a 64 GB M4 Pro Mac mini with `--gpu-ceiling-gib 36`, which is the default GPU limit of a 48 GB Mac. It is not a physical 48 GB Mac. On the host, wired memory peaked at `38.4 GiB`, which includes about `2.8 GiB` macOS had wired before the model loaded.
- The 64 GB column ran while a virtual machine on the same Mac held `3` to `4 GiB`. macOS swapped out about `489 MiB` of background pages during the vision run. There were `0` swapouts at boot, during the idle unload, and during the text speed session. macOS raised one memory-pressure warning, the server unloaded the tower once in response, and then kept it warm through the next 5 image encodes.
- Idle unload on the 64 GB build: loaded weights went from `38.88 GiB` at boot to `41.99 GiB` with the tower warm, and back to `38.88 GiB` after `65 s` idle.
- The M5 Ultra column used the 64 GB v1 weights. The vision tensors are identical in v1 and v2.
- `--no-vision` on the 48 GB v2 build: `13 / 13` checks, all three image request shapes refused with HTTP `400`, `32.5 GiB` wired after load, text speed unchanged.
- One bug showed up on real hardware before release. A request that finished in under `64` tokens could leave a stale memory reservation that the new image admission check counted, so the fifth image in a tight-mode run was refused with HTTP `503`. Text admission already cleared the reservation. The fix (`finish.zig`, `runtime/loop.zig`, `media_encode.zig`, with a unit test) is in this release, and every number above is from the fixed binary.

#### B. Text speed, `botdev.8` to `botdev.9`

Same flags on both releases (`--ctx-size 65536 --no-drafter --max-resident-models 1`, prompt cache off, MTP on or off as each row says, `256` tokens, temperature `0`, medians of 2 runs). Each cell is server-reported / client-observed tok/s. The 4-request rows are total / per stream.

| Workload | `botdev.8` | `botdev.9` | Change |
|---|---:|---:|---:|
| M4 Pro, 48 GB v2, one request, MTP off (Python chat) | `25.13` / `25.30` | `25.15` / `25.32` | `+0.1%` |
| M4 Pro, 48 GB v2, one request, MTP on (Python chat) | `35.10` / `36.14` | `37.65` / `37.80` | `+7.3%` / `+4.6%` |
| M4 Pro, 48 GB v2, one request, MTP on (prose) | `32.54` / `32.69` | `33.44` / `33.55` | `+2.8%` / `+2.6%` |
| M4 Pro, 48 GB v2, 4 requests at once, MTP off | `58.78` / `16.13` | `56.79` / `15.77` | `-3.4%` / `-2.2%` |
| M4 Pro, 64 GB v2, one request, MTP off (Python chat) | `25.81` / `25.99` | `25.80` / `25.98` | `0.0%` |
| M4 Pro, 64 GB v2, one request, MTP on (Python chat) | `35.86` / `36.87` | `32.63` / `32.71` | `-9.0%` |
| M4 Pro, 64 GB v2, one request, MTP on (prose) | `35.19` / `35.37` | `35.23` / `35.36` | `+0.1%` / `0.0%` |
| M4 Pro, 64 GB v2, 4 requests at once, MTP off | `61.21` / `16.74` | `61.18` / `16.98` | `0.0%` / `+1.4%` |
| M5 Ultra, 64 GB build, one request, MTP off (Python chat) | `87.03` / `87.72` | `87.37` / `88.06` | `+0.4%` |
| M5 Ultra, 64 GB build, one request, MTP on (Python chat) | `120.96` / `125.94` | `128.89` / `129.37` | `+6.6%` / `+2.7%` |
| M5 Ultra, 64 GB build, one request, MTP on (prose) | `122.25` / `122.87` | `132.01` / `132.67` | `+8.0%` / `+8.0%` |
| M5 Ultra, 64 GB build, 4 requests at once, MTP off | `220.57` / `59.27` | `224.90` / `60.84` | `+2.0%` / `+2.6%` |

On one request with MTP off, `botdev.9` is within `0.4%` of `botdev.8` on every row. Four requests at once moved between `-3.4%` and `+2.0%`. MTP speed depends on how many drafted tokens the model accepts and moves about `10%` from run to run, which covers the `-9.0%` cell and the gains next to it. `botdev.9` does not touch the text decode kernels. There were `0` swapouts and `0` Metal errors in all three sessions. On the M5 Ultra the `botdev.8` column is the 64 GB v2 weights and the `botdev.9` column is the 64 GB v1 weights, so that pair is a sanity check and not a matched A/B.

## Mistral 5 Nano 95B v2 weights for 48 GB and 64 GB Macs

The 48 GB and 64 GB repos now hold v2 weights. Both are the same size as v1 and load the same amount of memory. v1 stays available in each repo at git tag `v1` (`hf download <repo> --revision v1`).

What changed in the conversion: v2 zeroes the first-projection rows that feed an all-zero column in the second projection (`1,272,835` such columns, `2.168%` of expert hidden units), re-fits each expert's second projection to compensate for rounding error in the first, and then adjusts the row scales to match mean outputs. It works from the weights alone. The converter reads no calibration data. We picked each tier's bit split by scoring candidates on the same 64-document check reported below, so those quality numbers are not out-of-sample.

### Quality against Nano 95B Lossless

64 documents across 16 domains, top-20 logprobs, KL and total variation as lower bounds. A confident flip is a different top token where Lossless was at least `90%` sure.

| | 48 GB v1 | **48 GB v2** | 64 GB v1 | **64 GB v2** |
|---|---:|---:|---:|---:|
| Expert bits per weight (up / down projection) | `512` experts at `2.0 / 2.0` | `512` experts at `2.5 / 1.5` | `384` at `3.0 / 3.0` + `128` at `2.0 / 2.0` | `512` experts at `3.0 / 2.5` |
| Calibration data read by the converter | None | None | Routing counts from the 64 test documents | None |
| Text weights loaded | `31.0 GiB` | `31.0 GiB` | `38.9 GiB` | `38.9 GiB` |
| KL divergence | `0.1665` | **`0.1065`** | `0.0484` | `0.0477` |
| Total variation | `0.1513` | **`0.1165`** | `0.0772` | `0.0757` |
| Top-1 / Top-5 match | `79.16%` / `96.96%` | **`83.00%`** / **`97.94%`** | `88.34%` / `99.45%` | `89.66%` / `99.32%` |
| Confident flips | `18 / 518` | **`5 / 520`** | `1 / 518` | `0 / 520` |
| 12-task check (`low` / `high` effort) | `11/12` / `9/12` | `11/12` / `11/12` | `11/12` / `10/12` | `11/12` / `11/12` |

- **48 GB v2 is `36%` closer to Lossless than v1** (`0.1665 -> 0.1065`). On the positions both builds share, the paired difference is `-0.060` with a bootstrap `95%` interval of `[-0.075, -0.047]`. Confident flips fall `3.6x`. KL improved in `15` of `16` domains. Rust got worse (`0.0268 -> 0.0347`, `+29.6%`).
- **64 GB v2 matches v1.** The paired KL difference is `-0.0006` with a `95%` interval of `[-0.005, +0.004]`, which spans zero. `10` domains improved and `6` got worse, most of all Rust (`0.0102 -> 0.0225`). What v2 changes is the method: v1 chose its high-precision experts from routing counts over the test documents, and v2 needs no such data. It also shows `0` confident flips.
- **The 12-task check is a smoke test.** One sample per task at temperature `0`. The one miss on both v2 builds is a two-city tool task that Lossless also misses. We do not read a ranking against Lossless or v1 into it.
- **Where these were measured.** v2 rows: the full 64-document check on `botdev.7` on the M4 Pro (`1,459` and `1,460` valid positions), re-checked on `botdev.8` over 384 positions on both Macs (KL between `botdev.8` and `botdev.7` outputs `0.0015` to `0.0026`, `0` confident flips), with the 12-task check on `botdev.8`. v1 rows: `botdev.6` on the M5 Ultra (`1,449` valid positions).

### Speed and memory on `botdev.8`

Prompt cache off, `--ctx-size 65536`, `--max-concurrent 4` on the M4 Pro and `8` on the M5 Ultra, `256` tokens, medians of 2 runs. Decode cells are client-observed tok/s in the order Python chat / code completion / prose / reasoning. Server-reported speeds for the same requests run up to `1 tok/s` lower on the M4 Pro, and the ranges quoted in the notes span both. The multi-request rows use the Python chat prompt. With more than one request decoding, MTP mostly sits idle and on the M4 Pro costs a little, so those rows show both settings. The planted-fact prompts are 4,096 and 32,768 tokens, read with MTP off.

| Check | 48 GB v2, 64 GB M4 Pro | 64 GB v2, 64 GB M4 Pro | 48 GB v2, 256 GB M5 Ultra | 64 GB v2, 256 GB M5 Ultra |
|---|---:|---:|---:|---:|
| Startup (MTP off / on) | `5.6 s` / `6.6 s` | `8.2 s` / `7.7 s` | `4.1 s` / `3.1 s` | `4.1 s` / `3.6 s` |
| One request, MTP off | `25.3 / 24.9 / 25.3 / 25.2` | `26.0 / 25.7 / 26.0 / 26.0` | `85.6 / 84.6 / 85.6 / 85.6` | `87.7 / 86.8 / 87.8 / 87.6` |
| One request, MTP on | `36.1 / 39.3 / 32.7 / 33.8` | **`36.9 / 41.4 / 35.4 / 38.2`** | **`127.9 / 146.8 / 124.3 / 119.5`** | `125.9 / 137.6 / 122.9 / 126.4` |
| 2 requests at once, total (MTP off / on) | `37.4` / `34.4` | `38.8` / `31.8` | not run | not run |
| 4 requests at once, total (MTP off / on) | `58.8` / `57.5` | **`61.2`** / `60.3` | `214.8` / `214.5` | `220.6` / `219.0` |
| 8 requests at once, total (MTP off / on) | not run | not run | `309.7` / `308.2` | `320.0` / `317.6` |
| Planted fact in a 4K prompt (time to first token, read speed) | Pass, `10.0 s`, `409.0 tok/s` | Pass, `10.8 s`, `377.9 tok/s` | Pass, `1.33 s`, `3,087 tok/s` | Pass, `0.83 s`, `4,936 tok/s` |
| Planted fact in a 32K prompt | Pass, `81.4 s`, `402.8 tok/s` | Pass, `91.8 s`, `356.8 tok/s` | Pass, `5.78 s`, `5,670 tok/s` | Pass, `6.00 s`, `5,460 tok/s` |
| Wired memory, MTP run (before / after load / peak) | `3.40` / `32.64` / `35.55 GiB` | `2.82` / `40.59` / `43.23 GiB` | `4.42` / `34.45` / `36.78 GiB` | `4.42` / `42.39` / `45.03 GiB` |
| Wired memory, MTP-off run (before / after load / peak) | `2.83` / `32.34` / `37.76 GiB` | `2.83` / `40.22` / `44.40 GiB` | `4.42` / `34.15` / `42.64 GiB` | `4.43` / `42.03` / `51.32 GiB` |
| Swapouts / Metal errors | `0` / `0` | `0` / `0` | `0` / `0` | `0` / `0` |
| Streaming tool call and chat format | Pass | Pass | Pass | Pass |

- **64 GB build on the M4 Pro, re-measured at last.** Our previous M4 Pro numbers for this tier were from `botdev.6`: `23.5 tok/s` with MTP off, `28.1` to `36.0` with MTP on, `46.7` across 4 requests, and prompts read at `90.3` / `89.8 tok/s` (`49.3 s` for 4,453 tokens, `404.5 s` for 36,313). On `botdev.8` with v2 weights the same Mac runs `25.7` to `26.0` with MTP off, `35.2` to `41.4` with MTP on, `61.2` across 4 requests with MTP off, and reads prompts at `377.9` / `356.8 tok/s` (`10.8 s` for 4,096 tokens, `91.8 s` for 32,768). Prompt reading is about 4x faster. That part comes from the runtime (`botdev.7` and `botdev.8`), not from the v2 weights.
- **48 GB v2 decode speed against v1.** With MTP off on `botdev.8`, v2 measured `25.3 tok/s` on the M4 Pro against the `26.8` published for v1, about `5` to `6%` lower, and still above v1 on `botdev.7` (`24.0`). Those two `botdev.8` numbers were not run back to back: v1 was timed before the final `botdev.8` merge and v2 on the final binary. In the one matched run we have, on `botdev.7`, v2 was slightly faster with MTP off (`24.4` against `24.0`) and `1` to `9%` slower with MTP on (`35.7 / 32.7 / 34.3 / 39.9` against `36.1 / 35.5 / 37.8 / 40.1`). With MTP on, v2 ran `32.5` to `39.3 tok/s` on `botdev.8` and `33.4` to `37.8` on `botdev.9`, below the `38.1` to `48.0` in the v1 table. Expect v2 to run somewhat slower than v1's published numbers, most of all with MTP on.
- **The 48 GB tier at its own settings.** The M4 Pro columns above ran at 64K context and 4 concurrent requests on a 64 GB machine. At the 48 GB preset (`--gpu-ceiling-gib 36 --ctx-size 32768 --max-concurrent 2`, memory preflight on) the 48 GB v2 build booted and answered with peak wired memory of `32.41 GiB` with MTP off and `34.57 GiB` with MTP on, `0` swapouts. The vision suite in section A ran at the same preset with a `35.26 GiB` MLX peak.
- **Physical 48 GB Mac.** 48 GB v1 was smoke-tested on a stock 48 GB M4 MacBook Pro through `botdev-local` on `botdev.7`: `43.4` to `45.4 tok/s` on short chat replies with MTP on. 48 GB v2 has not run on a physical 48 GB Mac yet. Its speed, planted-fact, and 12-task runs used the 64 GB M4 Pro Mac mini at that Mac's stock limit. The boot check and the vision suite ran with it held to the 36 GiB ceiling. We have not measured a full 32K-token prompt under that ceiling.

### Updating from v1

`botdev-local update` compares each file's SHA-256 with the repo and fetches only what changed. The 8 native shards (vision, MTP, embeddings, output head, spine), the tokenizer, and the license are bit-identical between v1 and v2, so `13.0 GiB` is kept in place.

| Build | Kept in place | Downloaded by `botdev-local update` |
|---|---:|---:|
| 48 GB | `13.0 GiB` | `21.1 GiB` (28 expert shards) |
| 64 GB | `13.0 GiB` | `29.0 GiB` (28 expert shards) |

To stay on v1, pin it by hand: `hf download botdevhq/Mistral-5-Nano-95B-MLX-48GB --revision v1 --local-dir ./Mistral-5-Nano-95B-MLX-48GB-v1`.

## Earlier Mistral 5 Nano 95B results (v1 weights, `botdev.8`, `botdev.7` & `botdev.6`, prompt cache off)

Everything in this section was measured on the v1 weights, before image input existed. It is kept for history and for the release-to-release comparisons. All three builds keep all `512/512` routed experts and the full native 3-step MTP head intact in RAM with zero SSD offloading. On these releases the server was text only and never loaded the `3.11 GiB` Pixtral vision tower.

> **Tested hardware:**
> - **64 GB build (`38.9 GiB` loaded):** Measured live on a **stock 64 GB Apple M4 Pro Mac mini** (`botdev.6`, macOS `26.7.1`, `iogpu.wired_limit_mb = 0`, zero `sysctl` changes, `nax off`, `40.4 GiB` wired after load, `42.1 GiB` peak wired, `0` swapouts, `0` Metal errors) AND on a **256 GB Apple M5 Ultra** (full 64-doc quality check, 12-task check, 129K planted-fact check, `0` pageouts, `0` swapouts). **Not re-measured on the M4 Pro since `botdev.6`.** Its v1 `botdev.7` and `botdev.8` speeds were measured on the M5 Ultra only (Sections C and D). The v2 weights were measured on the M4 Pro on `botdev.8` and `botdev.9`, see the v2 section above.
> - **48 GB build (`31.0 GiB` loaded):** Measured live on the **stock 64 GB Apple M4 Pro Mac mini** (`botdev.8`, `2.8 GiB` wired before load, `32.7 GiB` wired after MTP load, `34.9 GiB` peak wired, `0` swapouts in both plain and MTP modes, `0` Metal errors) AND on the **256 GB Apple M5 Ultra** (`34.3 GiB` wired after load, `36.1 GiB` peak, `0` swapouts). 48 GB v1 was later smoke-tested on a stock 48 GB M4 MacBook Pro through `botdev-local` on `botdev.7` (`43.4` to `45.4 tok/s` on short chat replies with MTP on). The full tables here did not run on a physical 48 GB Mac.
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

With more than one request decoding, MTP mostly sits idle, so the 4- and 8-request rows reflect plain batched decoding. Calibration note for v1: `64 GB BG4v3` v1 selected its 384 high-tier experts (`3.0/3.0` bpw) from live routing counts over the 64-document corpus (in-sample for logprobs, held-out for all tasks and planted-fact checks); `48 GB BG4v3` v1 (`2.0/2.0` uniform) read no calibration data.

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
- [`botdevhq/Mistral-5-Nano-95B-MLX-Lossless`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-Lossless): same weights as Mistral's runtime, `57.6 GiB` on disk, `54.5 GiB` text loaded. Built for 96 to 128 GB Macs, tested on 256 GB M5 Ultra. Unchanged in this release.
- [`botdevhq/Mistral-5-Nano-95B-MLX-64GB`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-64GB): now v2, custom `BG4v3` at `3.0 / 2.5` bpw across all 512 experts, `42.0 GiB` on disk, `38.9 GiB` text loaded, `0.0477` KL, `0 / 520` confident flips. Measured on a stock 64 GB M4 Pro Mac mini and a 256 GB M5 Ultra. v1 (mixed `384@3.0 + 128@2.0`, `0.0484` KL) stays at git tag `v1`.
- [`botdevhq/Mistral-5-Nano-95B-MLX-48GB`](https://huggingface.co/botdevhq/Mistral-5-Nano-95B-MLX-48GB): now v2, custom `BG4v3` at `2.5 / 1.5` bpw across all 512 experts, `34.1 GiB` on disk, `31.0 GiB` text loaded, `0.1065` KL, `5 / 520` confident flips. Measured on a 64 GB M4 Pro Mac mini (including runs held to a 36 GiB ceiling) and a 256 GB M5 Ultra. v1 (uniform `2.0 / 2.0`, `0.1665` KL) stays at git tag `v1` and was smoke-tested on a physical 48 GB M4 MacBook Pro.

All three packs carry the `276`-tensor Pixtral vision tower and take images on `botdev.9`.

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
| **Memory Telemetry** (`vm_stat` snapshots through probes) | `216.21 GiB` wired after NIAH, `+11` load / `+0` run pageouts, `+0` Swap | **`217.08 GiB` wired after NIAH, `+17` load / `+0` NIAH / `+2` run pageouts, `+68` Swap pages (`1.06 MiB` in NIAH, `+0` after)** | **`0` pageouts during the 129K read** |
| **64-Doc Quality vs Original 512 GB** (`1,470` pos; `v2`/`v1` historical same-probe refs) | `0.0293` KL (lower bound), `0/633` confident flips | **`0.0270` KL (lower bound), `0.0550` total variation (lower bound), `0/633` confident flips** | **`-7.8%` KL (`3.78x` vs `v1`)** |

Compatible with all `botdevhq` DeepSeek-V4.1-Flash-1214 builds (each ships its `259`-tensor vision tower and takes images; pass `--no-vision` for text only):
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v3) (`BG4v3`, 212.83 GiB GPU weights)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB-v2)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-256GB)
- [`botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless`](https://huggingface.co/botdevhq/DeepSeek-V4.1-Flash-1214-MLX-Lossless)

## Key Additions Over Upstream `80260274`

- **Mistral 5 (`nemochonk`) lazy Pixtral vision (`v26.12.4-botdev.9`, `1a433c2e`):**
  - **Image input on by default, `0 GiB` at boot:** native BF16 Pixtral preprocessing and vision tower for Mistral 5 (`preprocess.zig`, `vision.zig`, `media.zig` under `src/plugins/nemochonk/`), loaded on the first image. `--no-vision` serves text only. `/v1/models` lists `"capabilities":["vision"]` and `"input_modalities":["text","image"]` when it is on.
  - **Typed image parts through the Tekken v15 renderer:** images keep their place in the conversation, including history, and expand to `[IMG]`, `[IMG_BREAK]`, and `[IMG_END]` tokens.
  - **Memory-aware admission:** each image is budgeted from the tower size plus a patch-scaled activation peak. Under `6 GiB` of headroom the server scales the image to at most `5,336` patches and unloads the `3.11 GiB` tower before text prefill. With more room the tower stays warm and unloads after `60 s` idle or under memory pressure. An image embedding cache skips the encoder for a repeated image.
  - **Admission fix found on hardware:** a request that finished in under `64` tokens could leave a stale memory reservation that the image admission check counted. Fixed in `finish.zig`, `runtime/loop.zig`, and `media_encode.zig`, with a unit test.
  - **Clean refusals:** an unsupported image returns HTTP `400` with the reason, not a `500`.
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
  - **Base Metal kernels:** `wide_residual_step`, `clamped_relu2`, `gdp_conv_silu`, `gdp_recurrence`, `gdp_mamba2_norm`, `gdp_wy_prep`, `gdp_wy_scan`, `fp8_e4m3_round`, `dsa_indexer_score`, `sparse_mqa_attn`, `sparse_mqa_split`, `dense_linear_decode`, `moe_mxfp4_w1`, `moe_mxfp4_w2`, `lm_head_f32`, plus 6 base `bg4_*` kernels. All 32 kernels in `botdev.8` have CPU/MLX or universal-kernel fallbacks and pass all five kernel contract checks across M1..M5 limits (the 3 NAX kernels are gated to M5-class GPUs).
  - **Native 3-step MTP speculative decoding:** Uses `mtp_layers.0` with exact verify/rollback over both GDP conv/SSM state and DSA sparse caches. Across 12 single-request runs, MTP accepted 1.14 draft tokens per round on average (37.9%) and never switched itself off.
  - **Tekken v15 tokenizer SDK & native Mistral 5 chat/reasoning/tool parser:** Unicode 15.1 pretokenizer (matches Mistral's reference encoder on 83/83 text vectors, 1000/1000 special IDs, all 8 official chat examples offline, and 7 of 7 live), typed renderer keeping untrusted user text as ordinary bytes, per-request `reasoning_effort` (`low`, `high`, `max`, plus automatic mapping for `minimal`/`medium`/`xhigh`/`none`), streaming `[THINK]` / `[/THINK]` splitting, and native `[TOOL_CALLS]` / `[ARGS]` function calling.
  - **Vision weight skip gate (`botdev.6` to `botdev.8`):** those releases were text only and never loaded the `3.11 GiB` Pixtral vision tower, while keeping the full checkpoint files intact. `botdev.9` replaces this with lazy loading, and `--no-vision` restores the old behavior.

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
  - **Verified quality (`1,470` common valid positions vs Original 512 GB reference):** KL lower bound `0.0270` (`3.78x` vs historical `v1` `0.1022`, `-7.8%` vs historical `v2` `0.0293`), total variation lower bound `0.0550` (vs `v2` `0.0582`), `Top-1 = 92.18%` (`99.46%` Top-5, EN & EU Prose/Math `94.04%`), `0/633` (`0.00%`) confident flips; plus `29/29` (`100%`) Top-1 and `0/14` confident flips on long-context `M >= 900` cases vs our BF16-spine `v3` baseline (`mean_kl = 0.0119`, `med_kl = 0.0049`; 15 of 29 cases are `L >= 1,024`, INT8-eligible by length, and 14 are `L = 900`).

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
