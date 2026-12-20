#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# Only the integer staging helper is used from the NAX header.
mkdir "$tmp/MetalPerformancePrimitives"
touch "$tmp/metal_tensor" "$tmp/MetalPerformancePrimitives/MetalPerformancePrimitives.h"
for fast in 0 1; do
    "${CXX:-c++}" -std=c++20 -O2 -fno-strict-aliasing -pthread -I"$tmp" \
        -DNC_BG4_FAST6="$fast" "$@" tests/bg4_ksc6.cpp -o "$tmp/check"
    "$tmp/check"
done
