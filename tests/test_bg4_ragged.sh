#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
cleanup() {
    local rc=$?
    rm -rf "$tmp"
    exit "$rc"
}
trap cleanup EXIT
mkdir "$tmp/MetalPerformancePrimitives"
touch "$tmp/metal_tensor" "$tmp/MetalPerformancePrimitives/MetalPerformancePrimitives.h"
python3 - >"$tmp/widths" <<'PY'
import json, os
if "CENSUS" in os.environ:
    with open(os.environ["CENSUS"]) as f:
        layers = {x["layer_num"]: x for x in json.load(f)["layers"]}
    for i, peak in [(5,5120), (16,2304), (33,7168)]:
        u = [max(256, (v+255)//256*256) for v in layers[i]["per_expert_u_eff_exact"]]
        assert len(u) == 512 and max(u) == peak
        print(*u)
else:
    for peak in (20,9,28):
        print(*(256*(1+i%peak) for i in range(512)))
PY
for fast in 0 1; do
    for mode in dense ragged; do
        flags=()
        if [[ $mode == ragged ]]; then flags+=(-DNC_BG4_RAGGED=1); fi
        "${CXX:-c++}" -std=c++20 -O2 -fno-strict-aliasing -I"$tmp" -DNC_BG4_FAST6="$fast" \
            ${flags[@]+"${flags[@]}"} "$@" tests/bg4_ragged.cpp -o "$tmp/check"
        echo "$mode"
        "$tmp/check" <"$tmp/widths"
    done
done
"${CXX:-c++}" -std=c++20 -O2 -fno-strict-aliasing -pthread "$@" tests/bg4_ragged_rht.cpp -o "$tmp/rht"
"$tmp/rht"
