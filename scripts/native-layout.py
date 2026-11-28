#!/usr/bin/env python3
"""Add native routing metadata to the pinned lossless DeepSeek-V4.1-Flash-1017 download."""
import json
from pathlib import Path
import sys

if len(sys.argv) != 2:
    sys.exit('usage: native-layout.py MODEL_DIR')

root = Path(sys.argv[1])
cfg = json.loads((root / 'config.json').read_text())['text_config']
geometry = [cfg[k] for k in ('num_hidden_layers', 'n_routed_experts', 'hidden_size', 'moe_intermediate_size')]
if geometry != [40, 384, 5120, 2304]:
    sys.exit('Expected the DeepSeek-V4.1-Flash-1017 lossless MLX pack.')
index = json.loads((root / 'model.safetensors.index.json').read_text())['weight_map']
shards = set(index.values())
if len(shards) != 80 or not all((root / s).is_file() for s in shards):
    sys.exit('Incomplete lossless pack.')
layers, experts, hidden, inter = geometry
bank = {'kind': 'hot', 'encoding': 'mxfp4', 'experts': list(range(experts))}
doc = {
    'format': 'twig-hybrid-overlay',
    'version': 1,
    'n_layers': layers,
    'n_experts': experts,
    'hidden': hidden,
    'inter': inter,
    'layer': [{'banks': [bank]} for _ in range(layers)],
    'files': {},
}
path = root / 'hybrid.json'
if path.exists():
    if json.loads(path.read_text()) != doc:
        sys.exit('A different hybrid.json already exists.')
else:
    with path.open('x') as f:
        json.dump(doc, f, separators=(',', ':'))
