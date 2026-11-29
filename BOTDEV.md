# bot.dev Unified Fork of mlx-serve

This repository ([botdevhq/mlx-serve](https://github.com/botdevhq/mlx-serve)) is bot.dev Labs' unified `26.11.4` fork of [ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve) (`e80d4baa`). One binary runs three single-box Mac Studio M5 Ultra setups with bit-exact greedy verification (`0` diffs against plain serial decode):

1. **DeepSeek-V4.1-Flash Lossless (512 GB M5 Ultra):** `136–167 tok/s` solo code/edit (`61` plain), **bit-exact batched speculative decode `109.9 / 148.9 / 157.7 tok/s` @ 2/3/4 concurrent** (`+36%` over plain batched at N=3, `0` diffs, `301.3 GiB` peak wired), **bit-exact JSON-schema + `<think>` speculative decode `97.1 tok/s` agg (`1.61×` serial, `103.5–124.1` strict schemas, up to `136.6 tok/s` `json_object` = `2.28×`, `86.4` `<think>`→JSON, `0` diffs)**, `5,575 tok/s` cold prefill @ 32K (`5,510` @ 131K). Optional public `--dspark-delta` draft adapter: [botdevhq/dspark-delta-DeepSeek-V4.1-Flash](https://huggingface.co/botdevhq/dspark-delta-DeepSeek-V4.1-Flash).
2. **DeepSeek-V4.1-Flash `twig` Hybrid (256 GB M5 Ultra):** `149–187 tok/s` solo code/edit (`70` plain), **bit-exact batched speculative decode `127.1 / 160.0–168.4 / 166.3–170.0 tok/s` @ 2/3/4 concurrent** (`+59%` over plain batched at N=4, `0` diffs, `214.4–216.0 GiB` peak wired), **bit-exact JSON-schema + `<think>` speculative decode `107.1 tok/s` agg (`1.59×` serial, `112.2–129.9` strict schemas, up to `143.6 tok/s` `json_object` = `2.06×`, `95.2` `<think>`→JSON, `0` diffs)** with `--dspark-overlap --dspark-queue 0.65`, `3,923 tok/s` cold prefill @ 32K (`3,965` @ 128K), `0.50s` cached TTFT, `98.2%` top-1 / `0.007` KL. Weights: [botdevhq/twig-DeepSeek-V4.1-Flash](https://huggingface.co/botdevhq/twig-DeepSeek-V4.1-Flash).
3. **Full 744B GLM-5.3 4-bit (512 GB M5 Ultra):** `48–58 tok/s` solo (`256K` ctx), **bit-exact batched speculative decode `52.7 / 58.3 / 61.8–62.2 tok/s` @ 2/3/4 concurrent** (`0` greedy & seeded stochastic diffs, `0.13s` 4-chat cached TTFT, `407.9 GiB` peak wired), **bit-exact JSON-schema + `<think>` speculative decode `41.5–43.3 tok/s` agg (`1.37–1.43×` serial, `46.6` strict schema, up to `55.2 tok/s` `json_object` = `1.81×`, `0` diffs)**, **`1,030 tok/s` cold prefill @ 8K** (`961` @ 32K via `ml-explore/mlx#4802` INT8 NAX QMM). 4-bit MTP head: [botdevhq/GLM-5.3-mtp-affine4](https://huggingface.co/botdevhq/GLM-5.3-mtp-affine4).

## Verified M5 Ultra Results (Unified `v26.11.4-botdev.5`)

All greedy runs below verified `0` token diffs against plain 1-row serial decode.

| Setup | Hardware | Solo decode (drafted / plain) | Concurrent batched spec (`N=2 / N=3 / N=4`) | JSON-schema + `<think>` spec (`0` diffs) | Cold prefill / memory |
|---|---|---:|---:|---:|---|
| **DeepSeek-V4.1-Flash Lossless** | 512 GB M5 Ultra | `136–167` code/edit (`61` plain) | **`109.9 / 148.9 / 157.7 tok/s`** | **`97.1` agg / `136.6` peak (`2.28×`)** | `5,575 tok/s` @ 32K (`5,510` @ 131K), `301.3 GiB` wired, optional [DSpark delta](https://huggingface.co/botdevhq/dspark-delta-DeepSeek-V4.1-Flash) |
| **DeepSeek-V4.1-Flash `twig` Hybrid** | 256 GB M5 Ultra | `149–187` code/edit (`70` plain) | **`127.1 / 160.0–168.4 / 166.3–170.0 tok/s`** | **`107.1` agg / `143.6` peak (`2.06×`)** | `3,923 tok/s` @ 32K (`3,965` @ 128K), `216.0 GiB` wired, `98.2%` top-1 / `0.007` KL, [HF pack](https://huggingface.co/botdevhq/twig-DeepSeek-V4.1-Flash) |
| **Full 744B GLM-5.3 4-bit** | 512 GB M5 Ultra | `48–58` (`27` plain) | **`52.7 / 58.3 / 61.8–62.2 tok/s`** | **`41.5–43.3` agg / `55.2` peak (`1.81×`)** | `1,030 tok/s` @ 8K (`961` @ 32K), `0.13s` 4-chat warm TTFT, `407.9 GiB` wired, `256K` ctx, [Q4 MTP](https://huggingface.co/botdevhq/GLM-5.3-mtp-affine4) |

## What This Fork Adds on Top of Upstream `e80d4baa`

- **Bit-exact greedy JSON-schema & `<think>` speculative decoding (`response_format: json_schema` / `json_object`):** Admits clean greedy grammar-constrained requests on native draft stages across all HTTP API surfaces, truncating drafts (including `<think>` copy rounds) against the JSON grammar automaton and unbounded reasoning boundaries before verify, using a suppression-aware argmax-first selector (`prepareArgmax`) that skips top-64 argsort on legal rows and routes rare misses to single-row top-64 or exact full-mask argmax (with full-vocab NaN parity, protocol-closer EOS delivery, and serial-exact repetition-loop guard alignment), rolling back on the first mismatch (`0` token diffs vs serial, including SSE streaming and `<think>`→JSON hand-offs).
- **Full 744B GLM-5.3 stack (`glm_moe_dsa` + `glm5_next` 64H DSA sparse NAX):** Hybrid `vqmv` verify kernels (zero-barrier L1 streaming for `K<=4` cutting `R=3/4` attention verify `25.4→9.9 ms` / `17.9→10.8 ms`, plus double-buffered direct-`u4` TG SRAM for `K>4` up to `R=16` and dual 64-bit ballot MoE dedup), Q4 DFlash2, Q4 MTP, zero-sync resident NAX prefill, auto-hybrid DFlash2 + MTP drafting, **multi-slot concurrent decode pool (`max_slots`, `kv_pool_gib`) with bit-exact batched speculative decoding across `N=2..4` slots (batched depth-by-depth MTP `draftBatch`, confidence-gated bonus verify rows up to `R<=10`, position-keyed RNG parity for seeded sampling, warm multi-chat prefix reuse, live join/leave & cancel)**, plus isolated streaming runtime.
- **Lossless DeepSeek-V4.1 prefill wins:** Audited lossless prompt-prefill pipeline from David Tai's PR #1256 (`ddalcu/mlx-serve`, `505081c6`), including wide reserve Metal buffers (`patches/mlx-metal-wide-reserve.patch`), staged NAX gathers, fused MXFP8 QMM, and flash prompt attention.
- **DeepSeek-V4.1 `twig` hybrid, exact decode, and bit-exact batched DSpark:** Mixed hot MXFP4 + cold compressed banks (`twig-hybrid-pack`), zero-copy all-hot native overlay (`twig-hybrid-overlay`), `vexact` multi-row verify, `--exact-group-verify` (bit-exact concurrent DSpark drafting + fused verify/argmax with async group finish cutting blocking syncs `4→2` up to `R=16` and startup pre-warming via `--dspark-warm`), per-state async draft-ahead overlap & GPU-queued verify drafting (`--dspark-overlap`, `--dspark-queue`, including constrained rounds), 128-bit ballot `--dec-hyb-dedup` up to `R=16`, `--dec-rows 8`, `--dec-attn-out-fast`, `--dec-proj-fast`, `--exact-batch` / `--exact-batch-max 2..16`, `--engram-mmap`, and `--dspark-delta` / `--dspark-grow` / `--dspark-grow-policy`.
- **MLX Metal INT8 NAX affine QMM:** Applies upstream [ml-explore/mlx#4802](https://github.com/ml-explore/mlx/pull/4802) (`c9108083`) via `patches/mlx-int8-qmm-nax-4802.patch`.

## Build From Source (Apple Silicon)

Requirements: macOS 26.2 or later on Apple Silicon, Xcode 26.2 or later with the Metal Toolchain (`xcodebuild -downloadComponent MetalToolchain`), and Homebrew.

```bash
git clone --recurse-submodules https://github.com/botdevhq/mlx-serve
cd mlx-serve
brew bundle install --file=Brewfile
./scripts/fetch-zig.sh
./scripts/fetch-llama.sh
./scripts/build-mlx.sh
./.zig-toolchain/zig build -Doptimize=ReleaseFast
```

`./scripts/build-mlx.sh` automatically reads `scripts/build-mlx-patches.txt` and applies three patches before compiling `lib/mlx-src` and `lib/mlxc-src` with M5 NAX kernels enabled:

- `patches/mlxc-gather-qmm-global-scale.patch`
- `patches/mlx-metal-wide-reserve.patch`
- `patches/mlx-int8-qmm-nax-4802.patch`

## Launch Recipes

Create a local API key in the server shell before launching DeepSeek-V4.1-Flash:

```bash
export MLXS_API_KEY="$(openssl rand -hex 32)"
```

### 1. DeepSeek-V4.1-Flash `twig` Hybrid (256 GB Mac Studio)

Place the standalone pack (209.38 GiB) and both original Engram shards (189.1 GiB) on the internal SSD, verify checksums, raise the GPU wired memory ceiling to 224 GiB (resets on reboot), and launch with the `256` profile:

```bash
hf download botdevhq/twig-DeepSeek-V4.1-Flash --local-dir ./pack
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --revision 08c8657f02291e11b6f6b63e0e16014f8e748518 --local-dir ./pack/engram
(cd ./pack && shasum -a 256 -c SHA256SUMS)
sudo sysctl iogpu.wired_limit_mb=229376
./scripts/serve-twig.sh 256 ./pack
```

Treat a 256 GB machine running this pack as a dedicated inference box so macOS keeps comfortable memory headroom outside the 224 GiB GPU ceiling.

### 2. DeepSeek-V4.1-Flash Lossless (512 GB Mac Studio)

Download the lossless pack, generate its all-hot `twig-hybrid-overlay` manifest, raise the wired ceiling to 448 GiB, and launch with the 512 profile:

```bash
sudo sysctl iogpu.wired_limit_mb=458752
hf download ddalcu/DeepSeek-V4.1-Flash-1017-MLX-Serve-Lossless \
  --revision 85002f89c120efa1bfa10afc497b253d6c90bc2f --local-dir ./native
python3 scripts/native-layout.py ./native
./scripts/serve-twig.sh 512 ./native
```

Both `serve-twig.sh` profiles warm DSpark shapes at startup and serve OpenAI, Anthropic, and Ollama APIs at `http://127.0.0.1:8080/v1` with `--verify-exact served,fused` enabled.

### 3. Full 744B GLM-5.3 4-bit (512 GB Mac Studio)

Download the base 4-bit checkpoint, our pre-extracted 4-bit affine MTP head ([botdevhq/GLM-5.3-mtp-affine4](https://huggingface.co/botdevhq/GLM-5.3-mtp-affine4)), and (optionally) Inco AI's DFlash2 drafter, then build a zero-copy snapshot-backed `mlx-stream` pack:

```bash
sudo sysctl iogpu.wired_limit_mb=458752
hf download mlx-community/GLM-5.3-4bit \
  --revision 81ad9b73c6188f808737dbb52458f082d249dcbe --local-dir ./GLM-5.3-4bit
hf download botdevhq/GLM-5.3-mtp-affine4 --local-dir ./glm53-mtp
hf download incoai/GLM-5.3-DFlash2 --local-dir ./GLM-5.3-DFlash2
python3 scripts/glm53_pack.py snapshot --src ./GLM-5.3-4bit --dst ./glm53-pack --bits 4
# Or extract the MTP head directly from zai-org/GLM-5.3 release shards:
# python3 scripts/glm53_mtp_affine.py --src ./GLM-5.3-release --dst ./glm53-mtp
```

Add an entry keyed by the **resolved absolute path** of `./glm53-pack` to `~/.mlx-serve/model-settings.json` (adjust `mtp_pack` and `dflash_pack` to your absolute paths, or omit either key to run without that drafter). Setting `max_slots: 4` and `kv_pool_gib: 24` enables the multi-slot concurrent decode pool (solo traffic runs full hybrid DFlash2 + MTP drafting; 2–4 overlapping streams automatically run bit-exact batched speculative decoding via shared MTP `draftBatch` + `R<=10` verify, and up to 4 chats retain warm KV prefixes):

```json
{
  "/abs/path/to/glm53-pack": {
    "ctx_size": 262144,
    "max_output": 32768,
    "prompt_cache_gib": 8,
    "resident_scratch": true,
    "fused_router": true,
    "decode_expert_major": true,
    "decode_commit_stride": 12,
    "prefill_call_rows": 16384,
    "resident_prefill": true,
    "prefill_nax_moe": true,
    "prefill_deq_mla": true,
    "mtp_depth": 3,
    "mtp_pack": "/abs/path/to/glm53-mtp",
    "mtp_quant4": true,
    "mtp_adaptive_p": 0.72,
    "mtp_adaptive_cum_p": 0.9,
    "dflash_pack": "/abs/path/to/GLM-5.3-DFlash2",
    "dflash_bits": 4,
    "dflash_block_size": 8,
    "dflash_adaptive": true,
    "dflash_pld": false,
    "hybrid_drafter": true,
    "max_slots": 4,
    "kv_pool_gib": 24
  }
}
```

Launch with `MLX_ENABLE_INT8_QMM=1` (for the `ml-explore/mlx#4802` INT8 NAX affine prefill path) and `--max-concurrent 4` to match `max_slots` (passing the same resolved absolute path used in `~/.mlx-serve/model-settings.json`):

```bash
MLX_ENABLE_INT8_QMM=1 ./zig-out/bin/mlx-serve \
  --model /abs/path/to/glm53-pack \
  --serve \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx-size 262144 \
  --max-concurrent 4
```

## Credits and Licensing

Built on David Dalcu's [mlx-serve](https://github.com/ddalcu/mlx-serve), combining David Tai's PR #1256 lossless prefill work, Inco AI's DFlash2, and Apple MLX's #4802 INT8 NAX affine QMM with bot.dev Labs' exact decode kernels, `twig` hybrid pack support, and Full GLM-5.3 integration. Sponsored by [bot.dev](https://bot.dev) and [Chatlio](https://chatlio.com).

Full credits live in [UPSTREAM-CREDITS.md](UPSTREAM-CREDITS.md). The engine is MIT licensed ([LICENSE](LICENSE)), third-party notices are in [NOTICE](NOTICE) and [LICENSE-APACHE-2.0](LICENSE-APACHE-2.0), and DeepSeek's MIT notice is in [LICENSE-DeepSeek](LICENSE-DeepSeek).
