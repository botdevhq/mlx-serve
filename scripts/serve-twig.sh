#!/bin/bash
set -eu
umask 077

if [[ $# -ne 2 ]]; then
  echo 'usage: serve-twig.sh 256|512 PACK' >&2
  exit 2
fi

: "${MLXS_API_KEY:?Set the local request key first.}"
pack=$2
if [[ ! -f "$pack/hybrid.json" ]]; then
  echo 'Missing pack manifest (hybrid.json)' >&2
  exit 1
fi

case "$1" in
  256)
    chunk=4096
    mem=512MB
    buffers=5
    format=twig-hybrid-pack
    export MLX_SERVE_DSV41_HOT_SORTED=17:128
    profile=(
      --max-concurrent 8
      --exact-batch
      --exact-batch-max 8
      --dec-hyb-dedup
      --prefix-cache-entries 2
      --dspark-overlap
      --dspark-queue 0.65
    )
    ;;
  512)
    chunk=11264
    mem=1536MB
    buffers=8
    format=twig-hybrid-overlay
    profile=(
      --max-concurrent 16
      --exact-batch
      --exact-batch-max 16
      --dec-hyb-dedup
    )
    ;;
  *)
    echo 'Choose 256 or 512' >&2
    exit 2
    ;;
esac

if ! python3 - "$pack/hybrid.json" "$format" <<'PY'
import json, sys
sys.exit(0 if json.load(open(sys.argv[1])).get("format") == sys.argv[2] else 1)
PY
then
  echo 'Wrong pack layout for this profile' >&2
  exit 1
fi

# Unified 26.11.4 defaults keep lossless PR #1256 wide prefill, CED lazy, and 8-bit LM head enabled.
export MLX_SERVE_CACHE_LIMIT=$((buffers << 30))

exec "$(dirname "$0")/../zig-out/bin/mlx-serve" \
  --model "$pack" \
  --host 127.0.0.1 \
  --port 8080 \
  --api-key-env MLXS_API_KEY \
  --api-key-strict \
  --no-plugins \
  --no-vision \
  --no-pld \
  --max-resident-models 1 \
  --ctx-size 262144 \
  --prefill-chunk "$chunk" \
  --prefix-cache-mem "$mem" \
  --prefix-cache-disk 50GB \
  --dspark \
  --no-drafter \
  --dec-bw \
  --dspark-copy-rows 8 \
  --dec-rows 8 \
  --fusion commitlate,routers6,engramcast,onehotc,stagefp4,stagebw \
  --verify-exact served,fused \
  --woa-fast \
  --attn-proj-fast-mode 5 \
  --router-fast=2 \
  --dec-attn-out-fast \
  --dec-proj-fast \
  --engram-mmap \
  --dspark-warm \
  --exact-group-verify \
  "${profile[@]}"
