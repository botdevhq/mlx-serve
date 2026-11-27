# glm_moe_dsa plugin

GLM-5.3 (`glm_moe_dsa`, GlmMoeDsaForCausalLM), served only from mlx-stream packs (`expert_streaming`): the routed
experts stream from the affine or EXL3 bank (`bank.zig`, `exl3_bank.zig`), the residents load from the shards the
index names (`glm_moe_dsa.zig` checks every tensor against their headers).

- Not a `plugin.zig` table: `arch.zig` wraps the arch for the engine's `modules/stream_glue.zig`, reached once per
  prompt, step, handover or draft round, never per layer. `glm5_next` claims `glm_moe_dsa` only to refuse it there.
- A pack this build does not implement is refused by name before any MLX array exists.
- A snapshot bank (`glm53_pack.py snapshot`) has no experts.bin: the affine bank's records are read from an MLX
  snapshot's own shards through `expert_io.ExtentFile`. Never read a shard at its unaligned offset: an F_NOCACHE read
  off the block leaves the file in the page cache. Every piece goes through whole blocks and a bounce buffer.
- Draft lane: the release's MTP layer (`glm_moe_dsa_mtp`), off unless the model's `mtp_depth` sets it.
- Oracle: the checkpoint's bundled `glm_moe_dsa.py` (mlx-lm's `deepseek_v32` with GLM's indexer schedule, fp32 indexer
  scores and router logits). Tests: `zig build mlx-stream-test`.
- A uniform mlx-lm conversion (mlx-community's 4-bit) quantizes the indexer's `wq_b` / `wk` / `weights_proj` too:
  config.json does not say, the shard headers do (`Config.indexer_affine`, `withIndexerOf`). Bind weights with the
  module's own config copy, never the caller's.
- `resident_scratch` / `prompt_cache_gib` (model-settings) are the memory settings of a box that holds every expert;
  both off by default. The stream refuses a prompt transient load on a short scratch by name (`ScratchRowsShort`).
- The resident fused decode route (`fused_decode`, `Experts.fusedRow`) is exact only while `header_dec_qmv4.metal`
  keeps MLX's 4-bit `qmv_fast` sums and serves ONE row: MLX's own kernel for the shared expert changes at two rows
  (qmv_wide) and at six (matrix units). An MLX bump re-runs `glm experts: the resident fused decode launches ...`.
- One decode row's indexer on that route (`Kernels.headSum`, `selectRow`, `Cache.keep_f32`) keeps MLX's f32 matmul: its
  kernel differs by device (simdgroup GEMM on an M4, the matrix units with TF32 on an M5), so it is never cloned. The
  head sum is exact only while MLX's `sum` over 32 rows is `col_reduce_looped`: an MLX bump re-runs `glm indexer: ...`.
